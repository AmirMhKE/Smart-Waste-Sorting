"""Streamlit preprocessing laboratory; all image processing lives in modules."""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from src.preprocessing.pipeline import PreprocessingConfig, PreprocessingPipeline
from src.utils.config import load_preprocessing_config

_SETTINGS_PATH = Path(__file__).resolve().parents[2] / "configs" / "streamlit_settings.json"


def _load_settings() -> PreprocessingConfig:
    """Load persistent UI settings, falling back field by field to defaults."""
    defaults = asdict(load_preprocessing_config())
    try:
        stored = json.loads(_SETTINGS_PATH.read_text(encoding="utf-8"))
        if isinstance(stored, dict):
            defaults.update({key: value for key, value in stored.items() if key in defaults})
    except (OSError, json.JSONDecodeError):
        pass
    # Older workbench defaults and manually edited files used internal names,
    # while Streamlit controls use readable labels.
    aliases = {
        "noise_method": {
            "none": "None",
            "gaussian": "Gaussian Blur",
            "gaussian blur": "Gaussian Blur",
            "median": "Median Blur",
            "median blur": "Median Blur",
            "bilateral": "Bilateral Filter",
            "bilateral filter": "Bilateral Filter",
        },
        "contrast_method": {
            "none": "None",
            "equalize": "Histogram Equalization",
            "histogram equalization": "Histogram Equalization",
            "clahe": "CLAHE",
        },
    }
    for field, choices in aliases.items():
        value = defaults[field]
        defaults[field] = choices.get(str(value).strip().lower(), value)
    return PreprocessingConfig(**defaults)


def _save_settings(config: PreprocessingConfig) -> None:
    """Persist the current sidebar settings for future app sessions."""
    _SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = _SETTINGS_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")
    temporary.replace(_SETTINGS_PATH)


def _png(image: np.ndarray) -> bytes:
    """Encode grayscale or RGB visualization arrays as PNG bytes."""
    data = image
    if data.ndim == 3:
        if data.shape[2] == 3:
            data = cv2.cvtColor(data, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".png", data)
    if not ok:
        raise ValueError("Could not encode image")
    return encoded.tobytes()


def _stage_for_display(name: str, image: np.ndarray, config: PreprocessingConfig) -> np.ndarray:
    """Convert non-RGB color-space output to RGB for correct UI rendering."""
    if name != "Color Space" or image.ndim != 3 or config.channel != "All":
        return image
    inverse = {
        "BGR": cv2.COLOR_BGR2RGB,
        "HSV": cv2.COLOR_HSV2RGB,
        "LAB": cv2.COLOR_LAB2RGB,
        "YCrCb": cv2.COLOR_YCrCb2RGB,
    }
    code = inverse.get(config.color_space)
    return cv2.cvtColor(image, code) if code is not None else image


def _crop_contact_sheet(
    crops, *, columns: int = 4, cell_width: int = 240, cell_height: int = 220
) -> np.ndarray:
    """Arrange every RGB crop in one labeled, responsive contact sheet."""
    rows = (len(crops) + columns - 1) // columns
    sheet = np.full((rows * cell_height, columns * cell_width, 3), 245, dtype=np.uint8)
    for index, crop in enumerate(crops):
        row, column = divmod(index, columns)
        image = crop.image
        max_width, max_height = cell_width - 16, cell_height - 40
        scale = min(max_width / image.shape[1], max_height / image.shape[0])
        width = max(1, int(round(image.shape[1] * scale)))
        height = max(1, int(round(image.shape[0] * scale)))
        resized = cv2.resize(
            image, (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        )
        x = column * cell_width + (cell_width - width) // 2
        y = row * cell_height + 8
        sheet[y : y + height, x : x + width] = resized
        label = (
            f"Object {crop.metadata.object_id} · "
            f"{crop.metadata.crop_width}x{crop.metadata.crop_height}"
        )
        cv2.putText(
            sheet,
            label,
            (column * cell_width + 8, row * cell_height + cell_height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )
    return sheet


def _controls(st) -> PreprocessingConfig:
    """Expose every pipeline setting in the sidebar."""
    saved = asdict(_load_settings())
    with st.sidebar:
        st.header("Pipeline configuration")
        with st.expander("Noise reduction", expanded=False):
            noise_method = st.selectbox(
                "Method",
                ["None", "Gaussian Blur", "Median Blur", "Bilateral Filter"],
                index=["None", "Gaussian Blur", "Median Blur", "Bilateral Filter"].index(
                    saved["noise_method"]
                ),
                key="setting_noise_method",
            )
            noise_kernel = st.slider(
                "Kernel size (odd)",
                1 if noise_method == "Gaussian Blur" else 3,
                21,
                int(saved["noise_kernel"]),
                2,
                key="setting_noise_kernel",
            )
            gaussian_sigma = st.slider(
                "Gaussian sigma",
                0.0,
                10.0,
                float(saved["gaussian_sigma"]),
                0.1,
                key="setting_gaussian_sigma",
            )
            bilateral_color_sigma = st.slider(
                "Bilateral color sigma",
                1.0,
                150.0,
                float(saved["bilateral_color_sigma"]),
                key="setting_bilateral_color_sigma",
            )
            bilateral_space_sigma = st.slider(
                "Bilateral space sigma",
                1.0,
                150.0,
                float(saved["bilateral_space_sigma"]),
                key="setting_bilateral_space_sigma",
            )
            borders = ["reflect101", "reflect", "replicate", "constant"]
            border_type = st.selectbox(
                "Border type",
                borders,
                index=borders.index(saved["border_type"]),
                key="setting_border_type",
            )
        with st.expander("Contrast enhancement", expanded=False):
            contrast_methods = ["None", "Histogram Equalization", "CLAHE"]
            contrast_method = st.selectbox(
                "Method",
                contrast_methods,
                index=contrast_methods.index(saved["contrast_method"]),
                key="setting_contrast_method",
            )
            clip_limit = st.slider(
                "CLAHE clip limit",
                0.1,
                10.0,
                float(saved["clip_limit"]),
                0.1,
                key="setting_clip_limit",
            )
            tile_grid_size = st.slider(
                "CLAHE tile grid width and height",
                1,
                16,
                int(saved["tile_grid_size"]),
                key="setting_tile_grid_size",
            )
        with st.expander("Color space", expanded=False):
            color_spaces = ["RGB", "BGR", "Grayscale", "HSV", "LAB", "YCrCb"]
            color_space = st.selectbox(
                "Output color space",
                color_spaces,
                index=color_spaces.index(saved["color_space"]),
                key="setting_color_space",
            )
            channels = ["All"] if color_space == "Grayscale" else ["All", "0", "1", "2"]
            selected_channel = saved["channel"] if saved["channel"] in channels else "All"
            channel = st.selectbox(
                "Output channel",
                channels,
                index=channels.index(selected_channel),
                key="setting_channel",
            )
        with st.expander("Threshold / segmentation", expanded=False):
            threshold_methods = ["Manual Binary", "Otsu", "Adaptive Mean", "Adaptive Gaussian"]
            threshold_method = st.selectbox(
                "Method",
                threshold_methods,
                index=threshold_methods.index(saved["threshold_method"]),
                key="setting_threshold_method",
            )
            threshold_value = st.slider(
                "Manual threshold",
                0,
                255,
                int(saved["threshold_value"]),
                key="setting_threshold_value",
            )
            block_size = st.slider(
                "Adaptive block size (odd)",
                3,
                51,
                int(saved["block_size"]),
                2,
                key="setting_block_size",
            )
            threshold_c = st.slider(
                "Adaptive constant C",
                -30.0,
                30.0,
                float(saved["threshold_c"]),
                0.5,
                key="setting_threshold_c",
            )
            invert = st.checkbox(
                "Inverse threshold", value=bool(saved["invert"]), key="setting_invert"
            )
        with st.expander("Morphological processing", expanded=False):
            opening = st.checkbox(
                "Opening (remove small foreground noise)",
                value=bool(saved["opening"]),
                key="setting_opening",
            )
            closing = st.checkbox(
                "Closing (fill small gaps)", value=bool(saved["closing"]), key="setting_closing"
            )
            erosion = st.checkbox("Erosion", value=bool(saved["erosion"]), key="setting_erosion")
            dilation = st.checkbox(
                "Dilation", value=bool(saved["dilation"]), key="setting_dilation"
            )
            kernel_shapes = ["Rectangle", "Ellipse", "Cross"]
            kernel_shape = st.selectbox(
                "Kernel shape",
                kernel_shapes,
                index=kernel_shapes.index(saved["kernel_shape"]),
                key="setting_kernel_shape",
            )
            kernel_size = st.slider(
                "Kernel size", 1, 31, int(saved["kernel_size"]), 2, key="setting_kernel_size"
            )
            iterations = st.slider(
                "Iterations", 1, 10, int(saved["iterations"]), key="setting_iterations"
            )
        with st.expander("Edge detection", expanded=False):
            edge_methods = ["None", "Canny", "Sobel", "Scharr"]
            edge_method = st.selectbox(
                "Detector",
                edge_methods,
                index=edge_methods.index(saved["edge_method"]),
                key="setting_edge_method",
            )
            canny_low = st.slider(
                "Canny lower threshold", 0, 500, int(saved["canny_low"]), key="setting_canny_low"
            )
            canny_high = st.slider(
                "Canny upper threshold", 0, 500, int(saved["canny_high"]), key="setting_canny_high"
            )
            sobel_kernel = st.select_slider(
                "Sobel kernel",
                [1, 3, 5, 7],
                value=int(saved["sobel_kernel"]),
                key="setting_sobel_kernel",
            )
        with st.expander("Contours, filters, and crops", expanded=False):
            contour_modes = ["External", "Tree", "List"]
            contour_mode = st.selectbox(
                "Contour retrieval",
                contour_modes,
                index=contour_modes.index(saved["contour_mode"]),
                key="setting_contour_mode",
            )
            min_area = st.number_input(
                "Minimum area (px²)",
                min_value=0.0,
                value=float(saved["min_area"]),
                key="setting_min_area",
            )
            max_area = st.number_input(
                "Maximum area (0 disables)",
                min_value=0.0,
                value=float(saved["max_area"]),
                key="setting_max_area",
            )
            min_aspect_ratio, max_aspect_ratio = st.slider(
                "Aspect ratio range",
                0.0,
                100.0,
                (float(saved["min_aspect_ratio"]), float(saved["max_aspect_ratio"])),
                key="setting_aspect_ratio",
            )
            min_solidity = st.slider(
                "Minimum solidity",
                0.0,
                1.0,
                float(saved["min_solidity"]),
                0.01,
                key="setting_min_solidity",
            )
            min_circularity = st.slider(
                "Minimum circularity",
                0.0,
                1.0,
                float(saved["min_circularity"]),
                0.01,
                key="setting_min_circularity",
            )
            st.caption("Bounding box size limits (pixels)")
            min_crop_width = st.number_input(
                "Minimum crop width",
                min_value=1,
                max_value=8192,
                value=int(saved["min_crop_width"]),
                step=1,
                key="setting_min_crop_width",
            )
            min_crop_height = st.number_input(
                "Minimum crop height",
                min_value=1,
                max_value=8192,
                value=int(saved["min_crop_height"]),
                step=1,
                key="setting_min_crop_height",
            )
            max_crop_width = st.number_input(
                "Maximum crop width",
                min_value=1,
                max_value=8192,
                value=int(saved["max_crop_width"]),
                step=1,
                key="setting_max_crop_width",
            )
            max_crop_height = st.number_input(
                "Maximum crop height",
                min_value=1,
                max_value=8192,
                value=int(saved["max_crop_height"]),
                step=1,
                key="setting_max_crop_height",
            )
            crop_padding = st.slider(
                "Crop padding", 0, 100, int(saved["crop_padding"]), key="setting_crop_padding"
            )
    values = locals()
    config = PreprocessingConfig(
        **{field: values[field] for field in PreprocessingConfig.__dataclass_fields__}
    )
    _save_settings(config)
    return config


def main() -> None:
    """Launch interactive image preprocessing workbench."""
    import streamlit as st

    st.set_page_config(page_title="Image Preprocessing Workbench", layout="wide")
    st.title("Image Preprocessing Workbench")
    st.caption(
        "Configure each stage in the sidebar and inspect its output, timing, and parameters."
    )
    config = _controls(st)
    uploads = st.file_uploader(
        "Upload images", type=["png", "jpg", "jpeg", "bmp", "webp"], accept_multiple_files=True
    )
    if not uploads:
        st.info("Upload one or more recycling images to begin.")
        return
    decoded = {}
    for upload in uploads:
        arr = cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if arr is not None:
            decoded[upload.name] = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    if not decoded:
        st.error("No uploaded files could be decoded.")
        return
    filename = st.selectbox("Image", list(decoded))
    result = PreprocessingPipeline(config).process(decoded[filename])
    st.sidebar.caption(
        f"Crop filters: {result.metadata['final_accepted_contours']} accepted · "
        f"{len(result.rejected_contours)} rejected"
    )
    tab_names = ["Overview", *result.stages.keys(), "Cropped Objects", "Final Result", "Downloads"]
    tabs = st.tabs(tab_names)
    with tabs[0]:
        st.image(
            result.original,
            caption=f"{filename} · {result.original.shape[1]} × {result.original.shape[0]}",
            use_container_width=True,
        )
        st.json(result.metadata)
    for tab, (name, stage) in zip(
        tabs[1 : 1 + len(result.stages)], result.stages.items(), strict=False
    ):
        with tab:
            display_image = _stage_for_display(name, stage.image, config)
            st.image(
                display_image,
                caption=f"{stage.image.shape[1]} × {stage.image.shape[0]}",
                use_container_width=True,
            )
            st.write(f"Processing time: {stage.elapsed_ms:.3f} ms")
            st.json(stage.parameters)
            st.download_button(
                f"Download {name}",
                _png(display_image),
                f"{name.lower().replace(' ', '_')}.png",
                "image/png",
                key=f"stage_{name}",
            )
    with tabs[-3]:
        st.subheader(f"Accepted objects: {len(result.crops)}")
        if not result.crops:
            st.info("No objects passed the current filters.")
        else:
            st.image(
                _crop_contact_sheet(result.crops),
                caption="All accepted object crops",
                use_container_width=True,
            )
        for start in range(0, len(result.crops), 4):
            cols = st.columns(4)
            for col, crop in zip(cols, result.crops[start : start + 4], strict=False):
                with col:
                    st.image(
                        crop.image,
                        caption=(
                            f"Object {crop.metadata.object_id}: "
                            f"{crop.metadata.crop_width}×{crop.metadata.crop_height}"
                        ),
                        use_container_width=True,
                    )
                    st.image(crop.mask, caption="Binary object mask", use_container_width=True)
                    st.json(
                        {
                            "bbox": [
                                crop.metadata.bbox_x,
                                crop.metadata.bbox_y,
                                crop.metadata.bbox_width,
                                crop.metadata.bbox_height,
                            ],
                            "area": crop.area,
                            "aspect_ratio": crop.aspect_ratio,
                            "solidity": crop.solidity,
                            "circularity": crop.circularity,
                        }
                    )
                    st.download_button(
                        "Download RGB crop",
                        _png(crop.image),
                        f"object_{crop.metadata.object_id:04d}.png",
                        "image/png",
                        key=f"crop_{crop.metadata.object_id}",
                    )
    with tabs[-2]:
        final = result.stages["Contrast Enhancement"].image
        show_crops = st.checkbox("show crops", value=False)
        displayed = final.copy()
        if show_crops:
            for crop in result.crops:
                x, y = crop.metadata.bbox_x, crop.metadata.bbox_y
                width, height = crop.metadata.bbox_width, crop.metadata.bbox_height
                cv2.rectangle(displayed, (x, y), (x + width - 1, y + height - 1), (0, 255, 0), 2)
        st.image(
            displayed,
            caption="Final enhanced image" + (" with detected crop boxes" if show_crops else ""),
            use_container_width=True,
        )
        st.download_button(
            "Download final image", _png(displayed), "final_preprocessed.png", "image/png"
        )
    with tabs[-1]:
        metadata = {
            "configuration": asdict(config),
            "run": result.metadata,
            "stages": {
                n: {
                    "elapsed_ms": s.elapsed_ms,
                    "shape": list(s.image.shape),
                    "parameters": s.parameters,
                }
                for n, s in result.stages.items()
            },
            "objects": [
                {
                    **asdict(c.metadata),
                    "area": c.area,
                    "aspect_ratio": c.aspect_ratio,
                    "solidity": c.solidity,
                    "circularity": c.circularity,
                }
                for c in result.crops
            ],
        }
        st.download_button(
            "Download metadata JSON",
            json.dumps(metadata, indent=2).encode(),
            "processing_metadata.json",
            "application/json",
        )
        bundle = io.BytesIO()
        with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, stage in result.stages.items():
                archive.writestr(
                    f"stages/{name.lower().replace(' ', '_')}.png",
                    _png(_stage_for_display(name, stage.image, config)),
                )
            for crop in result.crops:
                oid = crop.metadata.object_id
                archive.writestr(f"objects/object_{oid:04d}.png", _png(crop.image))
                archive.writestr(f"objects/object_{oid:04d}_mask.png", _png(crop.mask))
            archive.writestr("processing_metadata.json", json.dumps(metadata, indent=2))
        st.download_button(
            "Download all stages and crops (ZIP)",
            bundle.getvalue(),
            "preprocessing_artifacts.zip",
            "application/zip",
        )


if __name__ == "__main__":
    main()
