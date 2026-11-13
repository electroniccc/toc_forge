"""Pipeline orchestration: top-level stages and PDF bookmark injection."""

import gc
import logging
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from paddleocr import LayoutDetection, PaddleOCR

from .errors import EmptyTocError, TocNotFoundError
from .llm import LlmUsage, build_toc_llm, build_toc_vllm
from .ocr_engine import (
    DEFAULT_TOC_DETECT_MAX_PAGE,
    compute_page_offset,
    detect_toc_pages_by_continuity,
    detect_toc_pages_by_keyword,
    extract_toc_and_number_pages,
    get_number_box_pages,
    keep_longest_contiguous_pages,
    layout_pages_in_range,
    ocr_number_boxes,
    scan_toc_page_range,
)
from .page_map import (
    build_arabic_page_map,
    build_front_matter_offset,
    build_page_map,
    detect_roman_arabic_format,
    detect_segmented_offset,
    find_text_page_offset,
    resolve_pdf_page,
    map_toc_pages,
)
from .parsing import (
    inherit_page_numbers,
    reconstruct_toc1,
    repair_toc_tree,
    restore_toc_order,
)
from .utils import (
    _cache_space_lock,
    _roman_to_int,
    compute_file_hash,
    make_sure_onnx_model_exists,
    make_sure_model_exists,
    model_directory_name,
)

logger = logging.getLogger(__name__)


def _log_timing(stage: str, started_at: float, **details: object) -> None:
    """Write a consistently searchable debug timing record for a pipeline stage."""
    fields = " ".join(f"{key}={value}" for key, value in details.items())
    logger.debug(
        "timing stage=%s elapsed=%.2fs%s",
        stage,
        time.perf_counter() - started_at,
        f" {fields}" if fields else "",
    )


@dataclass(frozen=True, slots=True)
class BookmarkResult:
    """Named result returned by :func:`bookmark_pdf`."""

    pdf_bookmarks_path: str | None
    time_cost: float
    toc_tree: list[dict]
    input_tokens: int = 0
    output_tokens: int = 0


def build_toc_local_ocr(
    toc_pages: list[dict],
    page_imgs,
    ocr_model,
    do_debug: bool = False,
    output: str = "output",
    cache_dir: str | None = None,
    pdf_hash: str | None = None,
) -> list[dict]:
    """Build TOC tree from local OCR results using heuristic parsing."""
    from .ocr_engine import ocr_toc_pages

    toc_results = ocr_toc_pages(
        toc_pages,
        page_imgs,
        ocr_model,
        do_debug=do_debug,
        output=output,
        cache_dir=cache_dir,
        pdf_hash=pdf_hash,
    )

    # reconstruct structured TOC with y-offset for multi-page
    page_heights = [img.shape[0] for img in page_imgs]

    # per-page level detection + cross-page merge
    toc_tree1 = reconstruct_toc1(toc_results, page_heights)
    toc_tree1 = repair_toc_tree(toc_tree1)
    toc_tree1 = inherit_page_numbers(toc_tree1)
    toc_tree1 = restore_toc_order(toc_tree1)
    if do_debug:
        import json

        from .utils import NumpyEncoder

        perpage_path = os.path.join(output, "toc_tree1.json")
        with open(perpage_path, "w", encoding="utf-8") as f:
            json.dump(toc_tree1, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)
        print(f"[per-page] TOC saved to: {perpage_path}")
    return toc_tree1


def add_bookmarks_to_pdf(
    doc: pymupdf.Document,
    toc_tree: list[dict],
    page_offset: int,
    output_path: str | None,
    page_map: dict[str, int] | None = None,
    front_offset: int | None = None,
    arabic_segments: list[dict] | None = None,
) -> list[str]:
    """Add PDF outline (bookmarks) from a TOC tree using printed-page -> PDF index mapping.

    ``page_map`` (from :mod:`toc_forge.page_map`) converts "X-n" page
    numbers (Roman chapter + within-chapter Arabic, e.g. "I-2") to
    cumulative Arabic page numbers before applying the offset.
    ``front_offset`` maps front-matter pages that use Roman numerals
    ("vii") — their numbering is a separate system from the Arabic body
    pages, so they need their own offset.
    """

    def _page_num_to_pdf(page_num: int | str | None) -> int | None:
        """Map a printed page number to a 1-based PDF page number (pymupdf convention)."""
        return resolve_pdf_page(
            page_num, page_offset, page_map=page_map,
            front_offset=front_offset, arabic_segments=arabic_segments,
        )

    def _first_page_num(node: dict) -> int | str | None:
        """Find the first valid page number in a subtree."""
        pn = node.get("page_num")
        if isinstance(pn, (int, str)):
            return pn
        for child in node.get("children", []):
            result = _first_page_num(child)
            if result is not None:
                return result
        return None

    skipped_titles: list[str] = []

    def _build_outline(node: dict, level: int) -> list[list]:
        entries = []
        title = node["title"][:200]
        pn = node.get("page_num")
        # inherit page from first child if missing
        if not isinstance(pn, int) and not isinstance(pn, str):
            pn = _first_page_num(node)

        pdf_page = _page_num_to_pdf(pn)
        page_count = doc.page_count
        if pdf_page is None or not 1 <= pdf_page <= page_count:
            skipped_titles.append(title)
            logger.warning(
                "Skipping bookmark with unresolved/out-of-range page: %s (%r)",
                title,
                pn,
            )
            child_level = level
        else:
            entries.append([level, title, pdf_page])
            child_level = level + 1
        for child in node.get("children", []):
            entries.extend(_build_outline(child, child_level))
        return entries

    outline = []
    for node in toc_tree:
        outline.extend(_build_outline(node, 1))

    if not outline:
        raise EmptyTocError("目录中没有可解析页码的书签条目")
    if output_path is None:
        return skipped_titles
    doc.set_toc(outline)
    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{Path(output_path).stem}-", suffix=".tmp.pdf", dir=output_dir
    )
    os.close(fd)
    os.unlink(tmp_path)
    try:
        doc.save(tmp_path)
        os.replace(tmp_path, output_path)
    finally:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass
    return skipped_titles


def bookmark_pdf(
    input: str,
    output: str,
    model_dir: str,
    do_debug: bool = False,
    cache_dir: str | None = None,
    toc_strategy: str = "local_ocr",
    api_base_url: str | None = None,
    api_key: str | None = None,
    llm_name: str = "deepseek-v4-flash",
    vllm_name: str = "qwen3.6-35b-a3b",
    no_toc_cache: bool = False,
    device: str | None = None,
    llm_timeout: float = 600.0,
    cpu_threads: int | None = None,
    engine: str | None = None,
    enable_mkldnn: bool | None = None,
    ocr_model_size: str = "server",
    toc_detect_max_page: int | None = None,
    output_filename: str | None = None,
    write_bookmarked_pdf: bool = True,
) -> BookmarkResult:
    start_time = time.perf_counter()
    pdf_hash = compute_file_hash(input) if cache_dir else None

    def _run() -> BookmarkResult:
        return _bookmark_pdf_impl(
            input=input,
            output=output,
            model_dir=model_dir,
            do_debug=do_debug,
            cache_dir=cache_dir,
            toc_strategy=toc_strategy,
            api_base_url=api_base_url,
            api_key=api_key,
            llm_name=llm_name,
            vllm_name=vllm_name,
            no_toc_cache=no_toc_cache,
            device=device,
            llm_timeout=llm_timeout,
            cpu_threads=cpu_threads,
            engine=engine,
            enable_mkldnn=enable_mkldnn,
            ocr_model_size=ocr_model_size,
            toc_detect_max_page=toc_detect_max_page,
            output_filename=output_filename,
            write_bookmarked_pdf=write_bookmarked_pdf,
            pdf_hash=pdf_hash,
            start_time=start_time,
        )

    if cache_dir and pdf_hash:
        with _cache_space_lock(cache_dir, pdf_hash):
            return _run()
    return _run()


def _bookmark_pdf_impl(
    input: str,
    output: str,
    model_dir: str,
    do_debug: bool = False,
    cache_dir: str | None = None,
    toc_strategy: str = "local_ocr",
    api_base_url: str | None = None,
    api_key: str | None = None,
    llm_name: str = "deepseek-v4-flash",
    vllm_name: str = "qwen3.6-35b-a3b",
    no_toc_cache: bool = False,
    device: str | None = None,
    llm_timeout: float = 600.0,
    cpu_threads: int | None = None,
    engine: str | None = None,
    enable_mkldnn: bool | None = None,
    ocr_model_size: str = "server",
    toc_detect_max_page: int | None = None,
    output_filename: str | None = None,
    write_bookmarked_pdf: bool = True,
    *,
    pdf_hash: str | None = None,
    start_time: float | None = None,
) -> BookmarkResult:
    if start_time is None:
        start_time = time.perf_counter()
    stage_start = time.perf_counter()
    doc = pymupdf.open(input)
    llm_usage = LlmUsage()
    _log_timing("open_pdf", stage_start, pages=doc.page_count, cache=bool(cache_dir))

    def _ensure_model(model_name: str) -> str:
        if engine and engine.strip().lower() == "onnxruntime":
            make_sure_onnx_model_exists(model_dir, model_name)
        else:
            make_sure_model_exists(model_dir, model_name)
        return os.path.join(model_dir, model_directory_name(model_name, engine))

    layout_detection_model = "PP-DocLayout_plus-L"
    stage_start = time.perf_counter()
    layout_detection_model_dir = _ensure_model(layout_detection_model)
    _log_timing("prepare_layout_model_files", stage_start)

    # 引擎行为只在被显式指定时才传入，None 保持 PaddleX 默认：
    # - engine: 如 "onnxruntime" 时使用模型目录下的 inference.onnx 推理，
    #   避免依赖 paddle 运行时（WSL/Linux 已验证）
    # - cpu_threads: GUI 用它限制推理线程数（否则 paddlex 默认开 10 个 OpenMP
    #   线程占满 CPU，饿死 UI 主循环）
    # - enable_mkldnn: False 时关闭 MKLDNN —— paddle 3.3.1 的 oneDNN 新执行器
    #   在 Windows CPU 推理有 bug（ConvertPirAttribute2RuntimeAttribute 不支持
    #   ArrayAttribute<DoubleAttribute>，onednn_instruction.cc:118 崩溃），
    #   打包版 GUI 必须关闭；Linux 传 None 保持默认（启用）。
    _engine_kwargs = {}
    if engine:
        _engine_kwargs["engine"] = engine
    if cpu_threads:
        _engine_kwargs["cpu_threads"] = cpu_threads
    if enable_mkldnn is not None:
        _engine_kwargs["enable_mkldnn"] = enable_mkldnn
    stage_start = time.perf_counter()
    layout_model = LayoutDetection(
        model_name=layout_detection_model,
        model_dir=layout_detection_model_dir,
        device=device,
        **_engine_kwargs,
    )
    _log_timing("initialize_layout_model", stage_start, engine=engine, device=device)
    # 目录页批量扫描：一次扫 25 页，最多扫 min(toc_detect_max_page, 总页数) 页；
    # 某一批内看到目录页（布局 content 框）后批大小降为 10，直到连续 3 页非目录
    # 页才停止。每页布局结果按页缓存，二次使用不重复推理。
    max_pages = min(
        toc_detect_max_page if toc_detect_max_page else DEFAULT_TOC_DETECT_MAX_PAGE,
        doc.page_count,
    )
    stage_start = time.perf_counter()
    scan_end, _scan_toc = scan_toc_page_range(
        doc,
        layout_model,
        max_pages,
        do_debug=do_debug,
        output=output,
        cache_dir=cache_dir,
        pdf_hash=pdf_hash,
    )
    _log_timing("detect_toc_pages", stage_start, scanned_pages=scan_end, layout_toc_pages=len(_scan_toc))
    stage_start = time.perf_counter()
    page_imgs, layout_results = layout_pages_in_range(
        doc,
        layout_model,
        0,
        scan_end,
        do_debug=do_debug,
        output=output,
        cache_dir=cache_dir,
        pdf_hash=pdf_hash,
    )
    toc_pages, number_pages, all_boxes = extract_toc_and_number_pages(layout_results)
    _log_timing("load_toc_layout_results", stage_start, pages=scan_end, toc_pages=len(toc_pages), number_pages=len(number_pages))
    logger.debug(f"number_pages: {number_pages}")

    doc_ori_classify_model = "PP-LCNet_x1_0_doc_ori"
    stage_start = time.perf_counter()
    doc_ori_classify_model_dir = _ensure_model(doc_ori_classify_model)
    # OCR 模型规格：server（默认，精度高）或 mobile（CPU 上快一个量级，
    # GUI 打包版只有 CPU 可用，用 mobile 控制耗时）
    if ocr_model_size == "mobile":
        text_detection_model = "PP-OCRv5_mobile_det"
        text_recognition_model = "PP-OCRv5_mobile_rec"
    else:
        text_detection_model = "PP-OCRv5_server_det"
        text_recognition_model = "PP-OCRv5_server_rec"
    text_detection_model_dir = _ensure_model(text_detection_model)
    text_recognition_model_dir = _ensure_model(text_recognition_model)
    _log_timing("prepare_ocr_model_files", stage_start, ocr_model_size=ocr_model_size)

    # 无论哪种策略都创建 OCR 模型：llm/local_ocr 用它做目录 OCR，
    # 页码扫描（get_page_offset2）也需要它，vllm 策略同样需要。
    stage_start = time.perf_counter()
    ocr_model = PaddleOCR(
        use_doc_orientation_classify=True,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        doc_orientation_classify_model_dir=doc_ori_classify_model_dir,
        doc_orientation_classify_model_name=doc_ori_classify_model,
        text_detection_model_name=text_detection_model,
        text_detection_model_dir=text_detection_model_dir,
        text_recognition_model_name=text_recognition_model,
        text_recognition_model_dir=text_recognition_model_dir,
        device=device,
        **_engine_kwargs,
    )
    _log_timing("initialize_ocr_model", stage_start, engine=engine, device=device)

    # 布局漏检的目录页补充：页面上部有 paragraph_title 或页角 header 的文本为
    # "Contents"/"目录" 时也判为目录页（如英文教材 CONTENTS 页眉页，Layout
    # 只标了 text/header 而没有 content box）；补充页无 content box，OCR 过滤
    # 用合成的整页框（排除页眉页脚带与命中的标题框，避免 "CONTENTS v" 之类
    # 被解析成目录条目）。
    stage_start = time.perf_counter()
    toc_pages.extend(
        detect_toc_pages_by_keyword(
            all_boxes,
            page_imgs,
            ocr_model,
            skip={p["page"] for p in toc_pages},
            do_debug=do_debug,
            output=output,
            cache_dir=cache_dir,
            pdf_hash=pdf_hash,
            document=doc,
        )
    )
    _log_timing("toc_keyword_supplement", stage_start, toc_pages=len(toc_pages))
    # 目录页连续传播：英文书目录常跨多页，但只有首页带 "Contents" 标题
    # （如 OpenStax），后续页没有关键词可依；对已确认目录页的后续页检查
    # "行尾带页码"风格（"4.10 Antiderivatives 419"），符合则续上目录页。
    stage_start = time.perf_counter()
    toc_pages.extend(
        detect_toc_pages_by_continuity(
            toc_pages,
            all_boxes,
            page_imgs,
            ocr_model,
            do_debug=do_debug,
            output=output,
            cache_dir=cache_dir,
            pdf_hash=pdf_hash,
        )
    )
    _log_timing("toc_continuity_supplement", stage_start, toc_pages=len(toc_pages))
    # 目录页去噪：只保留最大连续页段，丢弃孤立误检（如 [5, 7, 8, 9] -> [7, 8, 9]）
    toc_pages = keep_longest_contiguous_pages(toc_pages)
    if not toc_pages:
        doc.close()
        raise TocNotFoundError("未检测到目录页")

    # 页码取样页：找到目录页后，从最后一个目录页的位置再往后扫描 20 页作为页码
    # 取样（布局 number box → 页码偏移计算）。取样区间可能超出目录扫描范围，
    # 需要补渲染 + 布局检测，并把新页的 number box 追加进 number_pages。
    # 因此布局模型比原先多存活一会儿（补扫完成后立即释放）。
    last_toc_page = max((p["page"] for p in toc_pages), default=-1)
    if last_toc_page >= 0:
        sampling_end = min(last_toc_page + 20 + 1, doc.page_count)
        if sampling_end > scan_end:
            stage_start = time.perf_counter()
            ext_imgs, ext_results = layout_pages_in_range(
                doc,
                layout_model,
                scan_end,
                sampling_end,
                do_debug=do_debug,
                output=output,
                cache_dir=cache_dir,
                pdf_hash=pdf_hash,
            )
            page_imgs.extend(ext_imgs)
            _, ext_number_pages, _ = extract_toc_and_number_pages(
                ext_results, start=scan_end
            )
            number_pages.extend(ext_number_pages)
            _log_timing("sample_page_number_layout", stage_start, pages=sampling_end - scan_end, number_pages=len(ext_number_pages))
            logger.debug(
                f"page-number sampling: extended layout scan to page "
                f"{sampling_end - 1} (last TOC page {last_toc_page})"
            )
    # 布局检测完成后布局模型不再需要，显式释放：onnxruntime 的 CUDA arena 对
    # 动态 shape 会膨胀到数 GB 且不自动归还，与 OCR 模型的 session 叠加可撑爆
    # 6GB 显存导致推理变慢；del + gc 后 onnxruntime session 销毁会归还显存。
    # Keep layout available for adaptive body-page sampling after long prefaces.

    stage_start = time.perf_counter()
    if toc_strategy == "vllm":
        llm_result = build_toc_vllm(
            toc_pages,
            page_imgs,
            do_debug=do_debug,
            output=output,
            cache_dir=cache_dir,
            pdf_hash=pdf_hash,
            no_toc_cache=no_toc_cache,
            llm_model=vllm_name,
            llm_api_key=api_key,
            llm_base_url=api_base_url,
            llm_timeout=llm_timeout,
        )
        toc_tree1 = llm_result.toc_tree
        llm_usage = llm_result.usage
    elif toc_strategy == "llm":
        llm_result = build_toc_llm(
            toc_pages,
            page_imgs,
            ocr_model,
            do_debug=do_debug,
            output=output,
            cache_dir=cache_dir,
            pdf_hash=pdf_hash,
            llm_model=llm_name,
            llm_api_key=api_key,
            llm_base_url=api_base_url,
            no_toc_cache=no_toc_cache,
            llm_timeout=llm_timeout,
        )
        toc_tree1 = llm_result.toc_tree
        llm_usage = llm_result.usage
    else:
        toc_tree1 = build_toc_local_ocr(
            toc_pages,
            page_imgs,
            ocr_model,
            do_debug=do_debug,
            output=output,
            cache_dir=cache_dir,
            pdf_hash=pdf_hash,
        )
    _log_timing("build_toc_tree", stage_start, strategy=toc_strategy, toc_pages=len(toc_pages), root_entries=len(toc_tree1))

    if not toc_tree1:
        doc.close()
        raise EmptyTocError("目录提取结果为空")

    # 页码偏移：直接用布局检测的 number box 位置截取小图 + PaddleOCR 扫描
    # （get_page_offset2），不再调用 PPStructureV3（加载子模型多、耗时长）。
    # 这里显式走三阶段而不是 get_page_offset2 wrapper，是为了拿到 number OCR
    # 结果做罗马页码格式检测（detect_roman_arabic_format）。
    stage_start = time.perf_counter()
    kept_pages = get_number_box_pages(number_pages, page_imgs)
    number_ocr_results = ocr_number_boxes(
        kept_pages,
        page_imgs,
        ocr_model,
        do_debug=do_debug,
        output=output,
        cache_dir=cache_dir,
        pdf_hash=pdf_hash,
    )
    page_offset = find_text_page_offset(doc, last_toc_page + 1)
    if page_offset is None:
        # Twenty pages after the TOC may still be Roman front matter. Extend
        # scanned PDFs in bounded batches until Arabic labels agree on an
        # offset, or a Roman-chapter page number format is identified.
        sampling_end = len(page_imgs)
        while True:
            body_results = [
                result
                for result in number_ocr_results
                if result["page"] > last_toc_page
            ]
            offsets = []
            for result in body_results:
                label = "".join(result["rec_texts"]).strip()
                if re.fullmatch(r"[1-9]\d*", label):
                    offsets.append(result["page"] - int(label))
            has_stable_arabic_offset = (
                offsets
                and max(offsets.count(offset) for offset in set(offsets)) >= 3
            )
            if detect_roman_arabic_format(body_results) or has_stable_arabic_offset:
                break
            end = min(sampling_end + 20, last_toc_page + 201, doc.page_count)
            if end <= sampling_end:
                doc.close()
                raise ValueError("Cannot determine body page numbering after the TOC")
            imgs, results = layout_pages_in_range(
                doc, layout_model, sampling_end, end,
                cache_dir=cache_dir, pdf_hash=pdf_hash,
            )
            page_imgs.extend(imgs)
            _, boxes, _ = extract_toc_and_number_pages(results, start=sampling_end)
            number_pages.extend(boxes)
            kept = get_number_box_pages(boxes, page_imgs)
            number_ocr_results.extend(ocr_number_boxes(
                kept, page_imgs, ocr_model, cache_dir=cache_dir, pdf_hash=pdf_hash,
            ))
            sampling_end = end
        body_results = [
            result
            for result in number_ocr_results
            if result["page"] > last_toc_page
        ]
        page_offset = compute_page_offset(body_results)
        if not detect_roman_arabic_format(body_results) and not has_stable_arabic_offset:
            doc.close()
            raise ValueError("Cannot determine body page numbering after the TOC")
    logger.info("Resolved body page offset: %s", page_offset)
    del layout_model
    gc.collect()
    _log_timing(
        "calculate_page_offset",
        stage_start,
        candidate_pages=len(number_pages),
        kept_pages=len(kept_pages),
        ocr_pages=len(number_ocr_results),
        page_offset=page_offset,
    )
    logger.debug(f"page_offset: {page_offset}")
    # front matter 偏移：有的书 front matter 用罗马页码（"vii"）、正文用阿拉伯
    # 数字（1, 2, ...），两套体系 offset 不同（如 Kibble：正文 offset 20，
    # front matter offset 0）。目录树里存在罗马字符串页码时，扫描目录后到
    # 正文起始（印刷 1 所在页 = page_offset + 1）之间的 front matter 页码。
    front_offset = None

    def _has_roman_page(nodes: list[dict]) -> bool:
        for n in nodes:
            pn = n.get("page_num")
            if isinstance(pn, str) and _roman_to_int(pn) is not None:
                return True
            if _has_roman_page(n.get("children", [])):
                return True
        return False

    if _has_roman_page(toc_tree1):
        toc_end = max((p["page"] for p in toc_pages), default=-1)
        front_offset = build_front_matter_offset(
            doc,
            toc_end + 1,
            page_offset + 1,
            ocr_model,
            cache_dir=cache_dir,
            pdf_hash=pdf_hash,
        )
        logger.debug(f"front matter offset: {front_offset}")

    # 罗马数字页码映射：正文页码为 "I-1"、"II-1"（罗马章号-章内阿拉伯页码）
    # 形式的书（如 Morin 力学），先检测格式，再把每章页码映射成累计阿拉伯
    # 页码，加书签时用映射后的页码计算偏移。
    page_map = None
    stage_start = time.perf_counter()
    if detect_roman_arabic_format(number_ocr_results):
        start_page = max((p["page"] for p in toc_pages), default=-1) + 1
        page_map = build_page_map(
            doc,
            start_page,
            doc.page_count,
            ocr_model,
            number_pages,
            page_imgs,
            cache_dir=cache_dir,
            pdf_hash=pdf_hash,
        )
        logger.info(
            f"roman page map: {len(page_map)} entries"
            if page_map
            else "roman page map: format detected but no entries found"
        )
    _log_timing("build_roman_page_map", stage_start, entries=len(page_map) if page_map else 0)

    # 分段页码映射：有些书（如 Shankar）印刷页码与 PDF 索引不是单一线性
    # 关系（章节边界跳号）。先抽样各章起始页检查 offset 是否一致，只有
    # 发现分段才全书扫描构建段表（书签 int 页码先查段表，段内线性、
    # 段间空洞取最近段反推）——单 offset 的书抽样即可，省去全书扫描。
    arabic_segments = None
    stage_start = time.perf_counter()
    if detect_segmented_offset(
        doc,
        ocr_model,
        toc_tree1,
        page_offset,
        number_pages,
        page_imgs,
        cache_dir=cache_dir,
        pdf_hash=pdf_hash,
    ):
        arabic_segments = build_arabic_page_map(
            doc,
            ocr_model,
            number_pages,
            page_imgs,
            cache_dir=cache_dir,
            pdf_hash=pdf_hash,
        )
    _log_timing(
        "detect_segmented_page_offset",
        stage_start,
        segments=len(arabic_segments) if arabic_segments else 0,
    )

    # OCR 模型用完即释放（onnxruntime 的 CUDA arena 显存不自动归还）
    stage_start = time.perf_counter()
    del ocr_model
    gc.collect()
    _log_timing("release_ocr_model", stage_start)

    # add bookmarks to PDF
    if write_bookmarked_pdf and not os.path.exists(output):
        os.makedirs(output)
    if output_filename is not None:
        if (
            os.path.basename(output_filename) != output_filename
            or not output_filename.lower().endswith(".pdf")
        ):
            raise ValueError("output_filename must be a PDF basename")
        output_basename = output_filename
    else:
        output_basename = f"{Path(input).stem}_bookmarked.pdf"
    pdf_bookmarks_path = (
        os.path.join(output, output_basename) if write_bookmarked_pdf else None
    )
    stage_start = time.perf_counter()
    skipped_titles = add_bookmarks_to_pdf(
        doc,
        toc_tree1,
        page_offset,
        pdf_bookmarks_path,
        page_map=page_map,
        front_offset=front_offset,
        arabic_segments=arabic_segments,
    )
    _log_timing("write_bookmarks", stage_start, skipped=len(skipped_titles))
    if skipped_titles:
        logger.warning(
            "Skipped %d unresolved bookmark(s): %s",
            len(skipped_titles),
            ", ".join(skipped_titles[:10]),
        )

    map_toc_pages(
        toc_tree1, page_offset, page_count=doc.page_count,
        page_map=page_map, front_offset=front_offset,
        arabic_segments=arabic_segments,
    )
    end_time = time.perf_counter()
    time_cost = end_time - start_time
    logger.debug(f"process {Path(input).stem} cost: {time_cost:.2f} seconds")
    doc.close()
    return BookmarkResult(
        pdf_bookmarks_path,
        time_cost,
        toc_tree1,
        llm_usage.input_tokens,
        llm_usage.output_tokens,
    )
