"""
ComfyUI custom nodes for FFmpeg-based video processing.

Node 1 — VideoConcat
    Concatenate two videos with optional transition (linear crossfade,
    cut-source, or cut-extend).  Resolution must match; frame-rate is
    auto-converted.  Audio is concatenated with matching transition
    (acrossfade / atrim+concat).  If only one video has audio, the other
    is treated as silence.  If neither has audio, the output has no audio.
    All processing is done via FFmpeg stream filters, so memory usage
    stays flat regardless of resolution or frame count.

Node 2 — VideoAddAudio
    Add or replace the audio track of a video.  Supports start / end
    alignment when video and audio durations differ.

Node 3 — VideoExtractSegment
    Extract a segment of frames (as IMAGE tensor) and corresponding
    audio from a video.  Frame-accurate positioning via FFmpeg.
    Returns silent audio if the video has no audio track.

Node 4 — VideoInfo
    Inspect a video and return its technical metadata (dimensions,
    frame rate, duration, frame count, codecs, bitrates, audio specs).

Node 5 — VideoResize
    Resize a video, mirroring KJNodes' ImageResizeKJv2 options
    (stretch / resize / crop / pad / pad_edge / pad_edge_pixel /
    pillarbox_blur / total_pixels + crop_position).  Video and audio
    streams are processed by FFmpeg filters only — no frame tensors.
"""

import os

try:
    import ffmpeg
except ImportError:
    ffmpeg = None

from .video_utils import (
    check_ffmpeg,
    get_video_path,
    get_video_info,
    get_audio_info,
    get_video_details,
    get_video_audio_info,
    extract_frames,
    extract_audio_segment,
    get_temp_path,
    save_audio_to_wav,
    create_video_output,
    build_resize_graph,
    resolve_video,
    video_encode_options,
    video_output_suffix,
    _channel_layout_name,
)


# ===================================================================
# Node 1 — Video Concatenation
# ===================================================================

class VideoConcat:
    """Concatenate two videos with transition effects using FFmpeg."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_video": (
                    "VIDEO",
                    {"tooltip": "The first (source) video to concatenate."},
                ),
                "extend_video": (
                    "VIDEO",
                    {"tooltip": "The second (extend) video to append."},
                ),
                "overlap": (
                    "INT",
                    {
                        "default": 15,
                        "min": 0,
                        "max": 10000,
                        "step": 1,
                        "tooltip": "Number of overlap frames for the transition.",
                    },
                ),
                "overlap_type": (
                    [
                        "linear_crossfade",
                        "cut_source",
                        "cut_extend",
                    ],
                    {
                        "tooltip": (
                            "linear_crossfade: smooth fade between the two videos. "
                            "cut_source: drop the last N frames of source, then concat. "
                            "cut_extend: drop the first N frames of extend, then concat."
                        ),
                    },
                ),
                "audio_sample_rate": (
                    [
                        "source_video",
                        "extend_video",
                    ],
                    {
                        "tooltip": (
                            "When the two videos have different audio sample rates, "
                            "resample the other video's audio to match the selected one. "
                            "source_video: use source video's sample rate. "
                            "extend_video: use extend video's sample rate."
                        ),
                    },
                ),
            },
            "optional": {
                "audio_codec": (
                    ["aac", "pcm_s24le"],
                    {"default": "aac", "tooltip": "PCM saves uncompressed 24-bit audio."},
                ),
            },
        }

    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "concat"
    CATEGORY = "FFmpeg Video"
    DESCRIPTION = (
        "Concatenate two videos with optional transition. "
        "Audio is concatenated with matching transition. "
        "Encodes using the extend video's codec for H.264, AV1, and ProRes."
    )

    # ------------------------------------------------------------------

    def concat(self, source_video, extend_video, overlap, overlap_type,
               audio_sample_rate, audio_codec="aac"):
        check_ffmpeg()

        # --- resolve file paths ---------------------------------------
        source_path = get_video_path(source_video)
        extend_path = get_video_path(extend_video)

        # --- probe video metadata -------------------------------------
        src = get_video_info(source_path)
        ext = get_video_info(extend_path)
        encode_options = video_encode_options(ext, h264_crf=23)
        pix_fmt = encode_options["pix_fmt"]

        # --- resolution check -----------------------------------------
        if src["width"] != ext["width"] or src["height"] != ext["height"]:
            raise ValueError(
                f"Resolution mismatch — source is "
                f"{src['width']}x{src['height']}, extend is "
                f"{ext['width']}x{ext['height']}. "
                f"Both videos must have the same resolution."
            )

        # --- frame-rate check -----------------------------------------
        need_fps_convert = abs(src["fps"] - ext["fps"]) > 0.01

        # --- overlap duration (seconds) -------------------------------
        if src["fps"] <= 0:
            raise ValueError(f"Invalid source frame rate: {src['fps']}")

        overlap_duration = overlap / src["fps"]

        # --- validate overlap -----------------------------------------
        if overlap > 0:
            if overlap_duration >= src["duration"]:
                raise ValueError(
                    f"Overlap ({overlap} frames = {overlap_duration:.2f}s) "
                    f"exceeds source duration ({src['duration']:.2f}s)."
                )
            if overlap_type == "cut_extend" and overlap_duration >= ext["duration"]:
                raise ValueError(
                    f"Overlap ({overlap} frames = {overlap_duration:.2f}s) "
                    f"exceeds extend duration ({ext['duration']:.2f}s)."
                )

        # --- probe audio streams --------------------------------------
        src_has_audio, src_sr, src_ch = get_video_audio_info(source_path)
        ext_has_audio, ext_sr, ext_ch = get_video_audio_info(extend_path)
        has_any_audio = src_has_audio or ext_has_audio

        # --- determine target sample rate -----------------------------
        if audio_sample_rate == "source_video":
            target_sr = src_sr if src_has_audio else ext_sr
        else:  # "extend_video"
            target_sr = ext_sr if ext_has_audio else src_sr

        # --- determine target channel count ---------------------------
        if src_has_audio and ext_has_audio:
            target_ch = max(src_ch, ext_ch)
        elif src_has_audio:
            target_ch = src_ch
        elif ext_has_audio:
            target_ch = ext_ch
        else:
            target_ch = 2  # irrelevant — no audio in output
        target_layout = _channel_layout_name(target_ch)

        # --- build inputs ---------------------------------------------
        source_input = ffmpeg.input(source_path)
        extend_input = ffmpeg.input(extend_path)

        # --- video filter graph ---------------------------------------
        # Convert extend frame rate if necessary
        if need_fps_convert:
            extend_v = ffmpeg.filter(
                extend_input.video, "fps", fps=src["fps"]
            )
        else:
            extend_v = extend_input.video

        source_v = source_input.video
        if overlap > 0 and overlap_type not in ("cut_source", "cut_extend"):
            # ---- linear crossfade via xfade ---------------------------
            offset = src["duration"] - overlap_duration
            # xfade needs full chroma resolution. Keep the output bit depth.
            fade_fmt = pix_fmt.replace("420", "444").replace("422", "444")
            source_v = ffmpeg.filter(source_v, "format", pix_fmts=fade_fmt)
            extend_v = ffmpeg.filter(extend_v, "format", pix_fmts=fade_fmt)
            s = ffmpeg.filter(source_v, "settb", "AVTB")
            e = ffmpeg.filter(extend_v, "settb", "AVTB")
            video = ffmpeg.filter(
                [s, e],
                "xfade",
                transition="fade",
                duration=overlap_duration,
                offset=offset,
            )
        else:
            if overlap > 0 and overlap_type == "cut_source":
                source_v = ffmpeg.filter(source_v, "trim", duration=src["duration"] - overlap_duration)
            elif overlap > 0 and overlap_type == "cut_extend":
                extend_v = ffmpeg.filter(extend_v, "trim", start=overlap_duration)
            s = ffmpeg.filter(source_v, "setpts", "PTS-STARTPTS")
            e = ffmpeg.filter(extend_v, "setpts", "PTS-STARTPTS")
            s = ffmpeg.filter(s, "format", pix_fmts=pix_fmt)
            e = ffmpeg.filter(e, "format", pix_fmts=pix_fmt)
            video = ffmpeg.concat(s, e, v=1, a=0)

        # --- audio filter graph ---------------------------------------
        audio = None
        if has_any_audio:
            # Source audio stream (or silence if no audio)
            if src_has_audio:
                src_audio = ffmpeg.filter(
                    source_input.audio, "aresample",
                    osr=target_sr, ochl=target_layout,
                )
            else:
                src_audio = ffmpeg.input(
                    f"anullsrc=channel_layout={target_layout}"
                    f":sample_rate={target_sr}",
                    f="lavfi",
                    t=src["duration"],
                ).audio

            # Extend audio stream (or silence if no audio)
            if ext_has_audio:
                ext_audio = ffmpeg.filter(
                    extend_input.audio, "aresample",
                    osr=target_sr, ochl=target_layout,
                )
            else:
                ext_audio = ffmpeg.input(
                    f"anullsrc=channel_layout={target_layout}"
                    f":sample_rate={target_sr}",
                    f="lavfi",
                    t=ext["duration"],
                ).audio

            # Apply the same transition as video
            if overlap == 0:
                # ---- simple audio concat --------------------------------
                src_a = ffmpeg.filter(src_audio, "asetpts", "PTS-STARTPTS")
                ext_a = ffmpeg.filter(ext_audio, "asetpts", "PTS-STARTPTS")
                audio = ffmpeg.concat(src_a, ext_a, v=0, a=1)

            elif overlap_type == "linear_crossfade":
                # ---- audio crossfade via acrossfade ---------------------
                audio = ffmpeg.filter(
                    [src_audio, ext_audio],
                    "acrossfade",
                    duration=overlap_duration,
                )

            elif overlap_type == "cut_source":
                # ---- trim source audio, then concat ---------------------
                trim_dur = src["duration"] - overlap_duration
                src_a = ffmpeg.filter(src_audio, "atrim", duration=trim_dur)
                src_a = ffmpeg.filter(src_a, "asetpts", "PTS-STARTPTS")
                ext_a = ffmpeg.filter(ext_audio, "asetpts", "PTS-STARTPTS")
                audio = ffmpeg.concat(src_a, ext_a, v=0, a=1)

            elif overlap_type == "cut_extend":
                # ---- trim extend audio, then concat ---------------------
                src_a = ffmpeg.filter(src_audio, "asetpts", "PTS-STARTPTS")
                ext_a = ffmpeg.filter(
                    ext_audio, "atrim", start=overlap_duration
                )
                ext_a = ffmpeg.filter(ext_a, "asetpts", "PTS-STARTPTS")
                audio = ffmpeg.concat(src_a, ext_a, v=0, a=1)

        # --- encode ---------------------------------------------------
        output_path = get_temp_path(video_output_suffix(ext, audio_codec if has_any_audio else "aac"))

        if audio is not None:
            out = ffmpeg.output(
                video, audio,
                output_path,
                acodec=audio_codec,
                **encode_options,
            )
        else:
            out = ffmpeg.output(
                video,
                output_path,
                **encode_options,
            )

        try:
            ffmpeg.run(out, overwrite_output=True, capture_stderr=True)
        except ffmpeg.Error as exc:
            stderr = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else str(exc)
            raise RuntimeError(f"FFmpeg encoding failed:\n{stderr}")

        return (create_video_output(output_path),)


# ===================================================================
# Node 2 — Add Audio to Video
# ===================================================================

class VideoAddAudio:
    """Add or replace the audio track of a video using FFmpeg."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": (
                    "VIDEO",
                    {"tooltip": "The target video."},
                ),
                "align": (
                    ["start", "end"],
                    {
                        "tooltip": (
                            "start: audio begins at the video start. "
                            "end: audio ends at the video end."
                        ),
                    },
                ),
            },
            "optional": {
                "audio": (
                    "AUDIO",
                    {"tooltip": "Audio input from ComfyUI audio nodes."},
                ),
                "audio_file": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Path to an audio file (used when no AUDIO input is connected).",
                    },
                ),
                "audio_codec": (
                    ["aac", "pcm_s24le"],
                    {"default": "aac", "tooltip": "PCM saves uncompressed 24-bit audio."},
                ),
            },
        }

    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "add_audio"
    CATEGORY = "FFmpeg Video"
    DESCRIPTION = (
        "Add or replace the audio track of a video. "
        "Supports start / end alignment for mismatched durations."
    )

    # ------------------------------------------------------------------

    def add_audio(self, video, align, audio=None, audio_file="", audio_codec="aac"):
        check_ffmpeg()

        # --- resolve video path ---------------------------------------
        video_path = get_video_path(video)
        vinfo = get_video_info(video_path)
        video_duration = vinfo["duration"]

        # --- resolve audio path ---------------------------------------
        audio_path = None
        is_temp_audio = False

        if audio is not None:
            audio_path = get_temp_path(".wav")
            save_audio_to_wav(audio, audio_path, sample_width=4 if audio_codec == "pcm_s24le" else 2)
            is_temp_audio = True
        elif audio_file and audio_file.strip():
            audio_path = audio_file.strip()
            if not os.path.exists(audio_path):
                raise FileNotFoundError(f"Audio file not found: {audio_path}")
        else:
            raise ValueError(
                "No audio input provided. "
                "Connect an AUDIO input or set audio_file path."
            )

        # --- probe audio ----------------------------------------------
        ainfo = get_audio_info(audio_path)
        audio_duration = ainfo["duration"]

        # --- determine output path early ------------------------------
        output_path = get_temp_path(video_output_suffix(vinfo, audio_codec))

        # --- build filter graph ---------------------------------------
        video_input = ffmpeg.input(video_path)
        audio_input = ffmpeg.input(audio_path)

        if align == "start":
            # Audio starts at video start.
            # If audio is longer, use -shortest to trim to video length.
            # If audio is shorter, video continues (audio simply ends early).
            if audio_duration > video_duration:
                out = ffmpeg.output(
                    video_input.video, audio_input.audio,
                    output_path,
                    vcodec="copy",
                    acodec=audio_codec,
                    **{"shortest": None},
                )
            else:
                out = ffmpeg.output(
                    video_input.video, audio_input.audio,
                    output_path,
                    vcodec="copy",
                    acodec=audio_codec,
                )

        else:  # end alignment
            if audio_duration > video_duration:
                # Trim the beginning so the audio tail aligns with video end
                trim_start = audio_duration - video_duration
                a = ffmpeg.filter(audio_input.audio, "atrim", start=trim_start)
                a = ffmpeg.filter(a, "asetpts", "PTS-STARTPTS")
            else:
                # Delay audio so it ends with the video
                delay_ms = int(round((video_duration - audio_duration) * 1000))
                if delay_ms > 0:
                    a = ffmpeg.filter(
                        audio_input.audio, "adelay", delays=delay_ms, all=1
                    )
                else:
                    a = audio_input.audio

            out = ffmpeg.output(
                video_input.video, a,
                output_path,
                vcodec="copy",
                acodec=audio_codec,
            )

        # --- run ffmpeg -----------------------------------------------
        try:
            ffmpeg.run(out, overwrite_output=True, capture_stderr=True)
        except ffmpeg.Error as exc:
            stderr = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else str(exc)
            raise RuntimeError(f"FFmpeg audio merge failed:\n{stderr}")

        # --- cleanup temp audio ---------------------------------------
        if is_temp_audio and os.path.exists(audio_path):
            try:
                os.remove(audio_path)
            except OSError:
                pass

        return (create_video_output(output_path),)


# ===================================================================
# Node 3 — Extract Frame Segment & Audio
# ===================================================================

class VideoExtractSegment:
    """Extract a segment of frames and audio from a video using FFmpeg."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": (
                    "VIDEO",
                    {"tooltip": "The source video to extract from."},
                ),
                "start_frame": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "step": 1,
                        "tooltip": "Frame number to start extraction from (0-indexed).",
                    },
                ),
                "length": (
                    "INT",
                    {
                        "default": 30,
                        "min": 1,
                        "step": 1,
                        "tooltip": "Number of frames to extract. "
                                   "Clamped to the remaining frames in the video.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("images", "audio")
    FUNCTION = "extract_segment"
    CATEGORY = "FFmpeg Video"
    DESCRIPTION = (
        "Extract a segment of frames (as IMAGE tensor) and corresponding "
        "audio from a video. Frame-accurate extraction via FFmpeg pipe. "
        "If the segment exceeds the video length, only available frames "
        "are returned. If the video has no audio, silent audio is returned."
    )

    # ------------------------------------------------------------------

    def extract_segment(self, video, start_frame, length):
        check_ffmpeg()

        # --- resolve video path ---------------------------------------
        video_path = get_video_path(video)
        vinfo = get_video_info(video_path)

        fps = vinfo["fps"]
        if fps <= 0:
            raise ValueError(f"Invalid frame rate: {fps}")

        total_frames = vinfo["frame_count"]
        width = vinfo["width"]
        height = vinfo["height"]

        # --- validate start_frame -------------------------------------
        if start_frame >= total_frames:
            raise ValueError(
                f"start_frame ({start_frame}) exceeds video frame count "
                f"({total_frames})."
            )

        # --- clamp length to remaining frames -------------------------
        remaining = total_frames - start_frame
        extract_length = min(length, remaining)

        # --- convert frame positions to time --------------------------
        start_time = start_frame / fps
        extract_duration = extract_length / fps

        # --- detect audio stream --------------------------------------
        has_audio, audio_sr, audio_ch = get_video_audio_info(video_path)

        # --- extract frames as IMAGE tensor ---------------------------
        images = extract_frames(
            video_path,
            start_time,
            extract_duration,
            width,
            height,
            extract_length,
        )

        # --- extract audio as AUDIO dict ------------------------------
        audio = extract_audio_segment(
            video_path,
            start_time,
            extract_duration,
            has_audio,
            audio_sr,
            audio_ch,
        )

        return (images, audio)


# ===================================================================
# Node 4 — Video Information
# ===================================================================

class VideoInfo:
    """Inspect a video and return its technical metadata."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": (
                    "VIDEO",
                    {"tooltip": "The video to inspect."},
                ),
            }
        }

    RETURN_TYPES = (
        "INT", "INT", "FLOAT", "FLOAT", "INT",
        "STRING", "INT",
        "INT", "INT", "INT", "STRING", "INT",
    )
    RETURN_NAMES = (
        "width", "height", "fps", "duration", "frame_count",
        "video_codec", "video_bitrate_kbps",
        "audio_channels", "audio_sample_rate", "audio_bit_depth",
        "audio_codec", "audio_bitrate_kbps",
    )
    FUNCTION = "inspect"
    CATEGORY = "FFmpeg Video"
    DESCRIPTION = (
        "Inspect a video file and return its technical metadata: "
        "dimensions, frame rate, duration, frame count, video codec and "
        "average bitrate, plus audio channel count, sample rate, bit "
        "depth, codec and average bitrate.  Audio fields are 0 / empty "
        "when the video has no audio track."
    )

    # ------------------------------------------------------------------

    def inspect(self, video):
        check_ffmpeg()

        video_path = get_video_path(video)
        info = get_video_details(video_path)

        return (
            info["width"],
            info["height"],
            info["fps"],
            info["duration"],
            info["frame_count"],
            info["video_codec"],
            info["video_bitrate_kbps"],
            info["audio_channels"],
            info["audio_sample_rate"],
            info["audio_bit_depth"],
            info["audio_codec"],
            info["audio_bitrate_kbps"],
        )


# ===================================================================
# Node 5 — Video Resize
# ===================================================================

class VideoResize:
    """Resize a video with FFmpeg stream filters (KJNodes-like options)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": (
                    "VIDEO",
                    {"tooltip": "The video to resize."},
                ),
                "width": (
                    "INT",
                    {
                        "default": 512,
                        "min": 0,
                        "max": 16384,
                        "step": 1,
                        "tooltip": "Target width in pixels (0 = keep the source width). "
                                   "For the aspect-preserving modes this is a bounding box.",
                    },
                ),
                "height": (
                    "INT",
                    {
                        "default": 512,
                        "min": 0,
                        "max": 16384,
                        "step": 1,
                        "tooltip": "Target height in pixels (0 = keep the source height). "
                                   "For the aspect-preserving modes this is a bounding box.",
                    },
                ),
                "upscale_method": (
                    [
                        "nearest-exact",
                        "bilinear",
                        "area",
                        "bicubic",
                        "lanczos",
                    ],
                    {
                        "default": "lanczos",
                        "tooltip": "Scaling interpolation — mapped to the FFmpeg "
                                   "scale filter: nearest-exact -> neighbor, "
                                   "bilinear, area, bicubic, lanczos.",
                    },
                ),
                "keep_proportion": (
                    [
                        "stretch",
                        "resize",
                        "crop",
                        "total_pixels",
                        "pad",
                        "pad_edge",
                        "pad_edge_pixel",
                        "pillarbox_blur",
                    ],
                    {
                        "default": "resize",
                        "tooltip": (
                            "stretch: force width x height, aspect ratio ignored. "
                            "resize: scale to fit inside width x height, aspect kept. "
                            "crop: crop to the width/height aspect ratio (crop_position), then scale. "
                            "total_pixels: scale so that w*h == width*height, aspect kept. "
                            "pad: fit + pad with pad_color. "
                            "pad_edge: fit + pad, border = mean colour of each edge line. "
                            "pad_edge_pixel: fit + pad, border = nearest edge pixels. "
                            "pillarbox_blur: fit + pad, border = blurred/dimmed cover frame."
                        ),
                    },
                ),
                "pad_color": (
                    "STRING",
                    {
                        "default": "0, 0, 0",
                        "tooltip": "Padding colour for the 'pad' mode: '0, 0, 0' (0-255), "
                                   "'0.0, 0.0, 0.0' (0-1), a colour name or '#rrggbb'.",
                    },
                ),
                "crop_position": (
                    [
                        "center",
                        "top",
                        "bottom",
                        "left",
                        "right",
                    ],
                    {
                        "default": "center",
                        "tooltip": "Where to crop from, and where to align the image "
                                   "inside the padded area.",
                    },
                ),
                "divisible_by": (
                    "INT",
                    {
                        "default": 2,
                        "min": 0,
                        "max": 512,
                        "step": 1,
                        "tooltip": "Width/height are rounded down to a multiple of this value. "
                                   "yuv420p needs even dimensions, so values below 2 are "
                                   "treated as 2.",
                    },
                ),
            },
            "optional": {
                "audio_codec": (
                    ["copy", "aac", "pcm_s24le"],
                    {"default": "copy", "tooltip": "Copy keeps the source audio codec when possible. PCM saves uncompressed 24-bit audio."},
                ),
            },
        }

    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "resize"
    CATEGORY = "FFmpeg Video"
    DESCRIPTION = (
        "Resize a video (and keep its audio) using FFmpeg stream filters, so "
        "memory usage stays flat regardless of resolution or frame count. "
        "The keep_proportion options mirror KJNodes' Resize Image v2 node. "
        "If the requested size equals the source size and no crop/pad is "
        "needed, the video stream is copied without re-encoding."
    )

    # ------------------------------------------------------------------

    def resize(self, video, width, height, upscale_method, keep_proportion,
               pad_color, crop_position, divisible_by, audio_codec="copy"):
        check_ffmpeg()

        # --- resolve the video file + lazy trim window -------------------
        # "Crop Video (Temporal)" and similar ComfyUI nodes are fully lazy:
        # they keep the original file and only record a trim offset
        # (start_time/duration). Honour it, otherwise re-encoding the whole
        # file would silently drop the temporal crop.
        video_path, start_time, duration = resolve_video(video)
        info = get_video_info(video_path)
        src_w = info["width"]
        src_h = info["height"]

        has_audio, _audio_sr, _audio_ch = get_video_audio_info(video_path)

        # --- build the filter graph -----------------------------------
        # Seek to the lazy-trim start at the *input* level so that both the
        # video and audio streams are aligned to the cropped window.
        video_input_kwargs = {}
        if start_time > 0:
            video_input_kwargs["ss"] = start_time
        video_input = ffmpeg.input(video_path, **video_input_kwargs)

        stream, out_w, out_h, changed = build_resize_graph(
            video_input.video,
            src_w,
            src_h,
            width,
            height,
            upscale_method=upscale_method,
            keep_proportion=keep_proportion,
            crop_position=crop_position,
            pad_color=pad_color,
            divisible_by=divisible_by,
        )

        output_path = get_temp_path(video_output_suffix(info, audio_codec if has_audio else "aac"))

        # Anamorphic sources (SAR != 1:1) would look distorted after a plain
        # scale, so reset the pixel aspect ratio to square pixels.
        sar = str(info.get("sar") or "1:1")
        if changed and sar not in ("1:1", "N/A", "0:1", ""):
            stream = ffmpeg.filter(stream, "setsar", 1)

        # --- assemble the output spec ---------------------------------
        # "copy" keeps the source audio untouched; it is retried with AAC
        # in case the source codec cannot be stored in the output container.
        out_args = {}
        if duration > 0:
            out_args["t"] = duration

        def _spec(acodec):
            if changed:
                spec = ffmpeg.output(
                    stream,
                    *([video_input.audio] if has_audio else []),
                    output_path,
                    acodec=acodec,
                    **video_encode_options(info, h264_crf=18),
                    **out_args,
                )
            else:
                # Nothing to do geometry-wise: remux without re-encoding.
                spec = ffmpeg.output(
                    video_input,
                    output_path,
                    vcodec="copy",
                    acodec=acodec,
                    **out_args,
                )
            return spec

        specs = [_spec(audio_codec)]
        if has_audio and audio_codec == "copy":
            specs.append(_spec("aac"))

        last_error = None
        for spec in specs:
            try:
                ffmpeg.run(spec, overwrite_output=True, capture_stderr=True)
                last_error = None
                break
            except ffmpeg.Error as exc:
                last_error = exc

        if last_error is not None:
            stderr = (
                last_error.stderr.decode("utf-8", errors="replace")
                if last_error.stderr
                else str(last_error)
            )
            raise RuntimeError(f"FFmpeg resize failed:\n{stderr}")

        return (create_video_output(output_path),)
