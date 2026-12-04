"""Tests for key-free host-client media preparation."""

from __future__ import annotations

import json
from pathlib import Path

from video_url_analyzer_mcp import server


def test_prepare_media_for_client_downloads_and_caches_video_without_key(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(server, "VIDEO_SOURCE_DIR", tmp_path / "sources")
    monkeypatch.setattr(server, "VIDEO_ASSET_DIR", tmp_path / "assets")
    monkeypatch.setattr(server, "_detect_post_type_for_routing", lambda url: "video")

    download_calls = 0

    def fake_download(url: str) -> list[str]:
        nonlocal download_calls
        download_calls += 1
        dl_dir = tmp_path / f"dl_{download_calls}"
        dl_dir.mkdir(parents=True, exist_ok=True)
        vid = dl_dir / "video.mp4"
        vid.write_bytes(b"fake-mp4-bytes" * 200)
        return [str(vid)]

    monkeypatch.setattr(server, "_download_video", fake_download)
    monkeypatch.setattr(
        server,
        "_validate_media_file_for_processing",
        lambda path, url=None, require_decodable=False: {
            "source_valid": True,
            "source_downloaded": True,
            "codec": "h264",
            "width": 1080,
            "height": 1920,
            "duration_seconds": 24.5,
        },
    )

    url = "https://www.instagram.com/reel/C_TEST12345/"
    first = json.loads(server.do_prepare_media_for_client(url))
    assert first["status"] == "success"
    assert first["media_type"] == "video"
    assert first["platform"] == "instagram"
    assert first["gemini_called"] is False
    assert first["reused_existing"] is False
    assert first["duration_seconds"] == 24.5
    assert Path(first["video_path"]).is_file()
    assert download_calls == 1

    # Second call reuses cache without calling _download_video again.
    second = json.loads(server.do_prepare_media_for_client(url))
    assert second["status"] == "success"
    assert second["reused_existing"] is True
    assert second["video_path"] == first["video_path"]
    assert download_calls == 1

    # force_refresh=True triggers fresh download.
    third = json.loads(server.do_prepare_media_for_client(url, force_refresh=True))
    assert third["status"] == "success"
    assert third["reused_existing"] is False
    assert download_calls == 2


def test_prepare_media_for_client_extracts_keyframes(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "VIDEO_SOURCE_DIR", tmp_path / "sources")
    monkeypatch.setattr(server, "VIDEO_ASSET_DIR", tmp_path / "assets")
    monkeypatch.setattr(server, "_detect_post_type_for_routing", lambda url: "video")

    dl_dir = tmp_path / "dl"
    dl_dir.mkdir()
    vid = dl_dir / "video.mp4"
    vid.write_bytes(b"fake-mp4-bytes" * 200)

    monkeypatch.setattr(server, "_download_video", lambda url: [str(vid)])
    monkeypatch.setattr(
        server,
        "_validate_media_file_for_processing",
        lambda path, url=None, require_decodable=False: {
            "codec": "h264",
            "width": 1080,
            "height": 1920,
            "duration_seconds": 20.0,
        },
    )

    extracted_timestamps: list[float] = []

    def fake_extract(source_path, ts_sec, out_path):
        extracted_timestamps.append(ts_sec)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(b"jpeg-bytes")

    monkeypatch.setattr(server, "_run_ffmpeg_extract_frame", fake_extract)

    res = json.loads(
        server.do_prepare_media_for_client(
            "https://www.instagram.com/reel/C_FRAMES1/",
            extract_frames=True,
            max_frames=4,
        )
    )
    assert res["status"] == "success"
    assert len(res["frame_paths"]) == 4
    assert all(Path(p).is_file() for p in res["frame_paths"])
    assert len(extracted_timestamps) == 4


def test_prepare_media_for_client_handles_instagram_carousel_fallback(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(server, "VIDEO_SOURCE_DIR", tmp_path / "sources")
    monkeypatch.setattr(server, "VIDEO_ASSET_DIR", tmp_path / "assets")
    # Simulate yt-dlp metadata failing so _detect_post_type_for_routing returns "unknown",
    # and _download_instagram_scrape falling back to image slides.
    monkeypatch.setattr(server, "_detect_post_type_for_routing", lambda url: "unknown")

    dl_dir = tmp_path / "dl_imgs"
    dl_dir.mkdir()
    img1 = dl_dir / "img_00.jpg"
    img2 = dl_dir / "img_01.jpg"
    img1.write_bytes(b"img1")
    img2.write_bytes(b"img2")

    monkeypatch.setattr(
        server,
        "_download_video",
        lambda url: [str(img1), str(img2)],
    )

    url = "https://www.instagram.com/p/C_CAROUSEL1/"
    res = json.loads(server.do_prepare_media_for_client(url))
    assert res["status"] == "success"
    assert res["media_type"] == "slideshow"
    assert res["gemini_called"] is False
    assert res["image_count"] == 2
    assert all(Path(p).is_file() for p in res["image_paths"])

    # Cached slideshow reuse
    cached = json.loads(server.do_prepare_media_for_client(url))
    assert cached["reused_existing"] is True
    assert cached["image_paths"] == res["image_paths"]


def test_prepare_media_for_client_rejects_disallowed_url():
    res = json.loads(server.do_prepare_media_for_client("https://example.com/video.mp4"))
    assert res["status"] == "error"
    assert res["gemini_called"] is False


def test_download_video_prefers_os_dns_when_curl_cffi_dns_unavailable(
    monkeypatch, tmp_path
):
    temp_dir = tmp_path / "dl"
    temp_dir.mkdir()
    attempts: list[dict] = []

    class FakeYoutubeDL:
        def __init__(self, opts):
            attempts.append(opts)
            self._request_director = type(
                "Director",
                (),
                {"handlers": {"Urllib": object(), "CurlCFFI": object()}},
            )()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def download(self, urls):
            assert "CurlCFFI" not in self._request_director.handlers
            out = Path(attempts[-1]["outtmpl"].replace("%(ext)s", "mp4"))
            out.write_bytes(b"video bytes" * 200)

    monkeypatch.setattr(server, "_CURL_CFFI_DNS_UNAVAILABLE", True)
    monkeypatch.setattr(server.tempfile, "mkdtemp", lambda prefix: str(temp_dir))
    monkeypatch.setattr(server.yt_dlp, "YoutubeDL", FakeYoutubeDL)
    monkeypatch.setattr(server, "_check_download_size", lambda path: path)
    monkeypatch.setattr(
        server, "_validate_media_file_for_processing", lambda path, url=None: {}
    )

    result = server._download_video("https://www.instagram.com/reel/C_OSDNS1/")
    assert result == [str(temp_dir / "video.mp4")]
    assert len(attempts) == 1
    assert "impersonate" not in attempts[0]


def test_extract_instagram_post_meta_and_cached_video_response(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "VIDEO_SOURCE_DIR", tmp_path / "sources")
    monkeypatch.setattr(server, "VIDEO_ASSET_DIR", tmp_path / "assets")
    html = (
        '<html><head><meta property="og:description" content="Fallback desc"></head>'
        '<body>{"user":{"username":"dev_creator"},"caption":{"text":"Repo: github.com/acme/tool\\nLine 2"}}</body></html>'
    )
    meta = server._extract_instagram_post_meta(html)
    assert meta["author"] == "@dev_creator"
    assert "github.com/acme/tool" in meta["caption"]

    url = "https://www.instagram.com/reel/C_META1/"
    vid_id = server._video_id_from_url(url)
    src = server._source_dir(vid_id) / "source.mp4"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(b"fake-mp4-bytes" * 200)
    server._save_source_meta(vid_id, meta)
    monkeypatch.setattr(
        server,
        "_validate_media_file_for_processing",
        lambda path, url=None, require_decodable=False: {
            "codec": "h264",
            "width": 1080,
            "height": 1920,
            "duration_seconds": 15.0,
        },
    )

    res = json.loads(server.do_prepare_media_for_client(url))
    assert res["status"] == "success"
    assert res["caption"] == meta["caption"]
    assert res["author"] == "@dev_creator"


def test_build_client_contact_sheet_uses_ffmpeg_when_available(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "VIDEO_ASSET_DIR", tmp_path / "assets")
    frames = []
    for i in range(4):
        f = tmp_path / f"f_{i}.jpg"
        f.write_bytes(b"jpg")
        frames.append(str(f))

    monkeypatch.setattr(server, "_check_ffmpeg_available", lambda: {"available": True, "ffmpeg": "ffmpeg"})

    def fake_run(cmd, capture_output, text, timeout):
        Path(cmd[-1]).write_bytes(b"sheet-jpg")
        return type("Proc", (), {"returncode": 0, "stderr": "", "stdout": ""})()

    monkeypatch.setattr(server.subprocess, "run", fake_run)
    sheet = server._build_client_contact_sheet("vid123", frames, force_refresh=True)
    assert sheet is not None
    assert Path(sheet).read_bytes() == b"sheet-jpg"
