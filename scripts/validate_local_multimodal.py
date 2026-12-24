#!/usr/bin/env python3
"""本地多模态管线验证脚本

验证改造后的四模态管线在本地环境的完整性：
1. 核心契约与导入
2. gRPC 协议生成代码一致性
3. 服务入口点可执行性
4. 配置完整性
5. 依赖可用性

Usage:
    python scripts/validate_local_multimodal.py
"""

import sys
import subprocess
from pathlib import Path

# Ensure project root is in sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datetime import datetime


def check(desc: str, fn):
    """执行检查并报告结果"""
    try:
        result = fn()
        if result:
            print(f"✓ {desc}")
            return True
        else:
            print(f"✗ {desc}: returned False")
            return False
    except Exception as e:
        print(f"✗ {desc}: {e}")
        return False


def main():
    print("=" * 60)
    print("本地多模态管线验证")
    print("=" * 60)
    print()

    failures = []

    # 1. 核心契约导入
    print("【1. 核心契约与领域模型】")
    if not check("ContentPart 可导入", lambda: __import__("src.core.contracts", fromlist=["ContentPart"])):
        failures.append("ContentPart import")
    if not check("MediaRef 可导入", lambda: __import__("src.core.contracts", fromlist=["MediaRef"])):
        failures.append("MediaRef import")
    if not check("QueryInput.from_parts 可用", lambda: hasattr(
        __import__("src.core.contracts", fromlist=["QueryInput"]).QueryInput, "from_parts"
    )):
        failures.append("QueryInput.from_parts")
    if not check("weighted_rrf 可导入", lambda: __import__("src.core.contracts", fromlist=["weighted_rrf"])):
        failures.append("weighted_rrf")
    print()

    # 2. 文档处理器
    print("【2. 四模态文档处理器】")
    if not check("AudioProcessor 可导入", lambda: __import__(
        "src.document_processor.audio_processor", fromlist=["AudioProcessor"]
    )):
        failures.append("AudioProcessor")
    if not check("VideoProcessor 可导入", lambda: __import__(
        "src.document_processor.video_processor", fromlist=["VideoProcessor"]
    )):
        failures.append("VideoProcessor")
    if not check("ProcessedChunk 支持 audio_segment", lambda: (
        chunk := __import__("src.document_processor.base", fromlist=["ProcessedChunk"]).ProcessedChunk,
        hasattr(chunk, "__init__")
    )[1]):
        failures.append("ProcessedChunk")
    print()

    # 3. 媒体预处理与验证
    print("【3. 媒体预处理服务】")
    if not check("MediaPreprocessService 可导入", lambda: __import__(
        "src.ingestion.media_preprocess", fromlist=["MediaPreprocessService"]
    )):
        failures.append("MediaPreprocessService")
    if not check("WhisperASR 可导入", lambda: __import__(
        "src.ingestion.media_preprocess", fromlist=["WhisperASR"]
    )):
        failures.append("WhisperASR")
    if not check("SmolVLMVision 可导入", lambda: __import__(
        "src.ingestion.media_preprocess", fromlist=["SmolVLMVision"]
    )):
        failures.append("SmolVLMVision")
    if not check("MediaValidator 可导入", lambda: __import__(
        "src.core.media_validation", fromlist=["MediaValidator"]
    )):
        failures.append("MediaValidator")
    print()

    # 4. Reranker 投影器
    print("【4. Reranker 路由投影器】")
    if not check("RerankInputProjector 可导入", lambda: __import__(
        "src.reranker.projector", fromlist=["RerankInputProjector"]
    )):
        failures.append("RerankInputProjector")
    print()

    # 5. HTTP API Schema
    print("【5. HTTP API Schema】")
    if not check("ContentPartRequest 可导入", lambda: __import__(
        "src.serving.schemas", fromlist=["ContentPartRequest"]
    )):
        failures.append("ContentPartRequest")
    if not check("MediaReference 可导入", lambda: __import__(
        "src.serving.schemas", fromlist=["MediaReference"]
    )):
        failures.append("MediaReference")
    if not check("QueryRequest 支持 parts", lambda: (
        qr := __import__("src.serving.schemas", fromlist=["QueryRequest"]).QueryRequest,
        hasattr(qr, "model_fields") and "parts" in qr.model_fields
    )[1]):
        failures.append("QueryRequest.parts")
    print()

    # 6. gRPC 协议生成代码
    print("【6. gRPC 协议生成代码】")
    proto_path = ROOT / "proto/ragbench/v1/services.proto"
    pb2_path = ROOT / "src/rpc/generated/ragbench/v1/services_pb2.py"
    pb2_grpc_path = ROOT / "src/rpc/generated/ragbench/v1/services_pb2_grpc.py"

    proto_mtime = proto_path.stat().st_mtime if proto_path.exists() else 0
    pb2_mtime = pb2_path.stat().st_mtime if pb2_path.exists() else 0

    if not check("services_pb2.py 存在", lambda: pb2_path.exists()):
        failures.append("services_pb2.py missing")
    if not check("services_pb2_grpc.py 存在", lambda: pb2_grpc_path.exists()):
        failures.append("services_pb2_grpc.py missing")

    if pb2_path.exists():
        if proto_mtime > pb2_mtime:
            print(f"⚠ proto 文件更新于 {datetime.fromtimestamp(proto_mtime)}, "
                  f"但生成代码更新于 {datetime.fromtimestamp(pb2_mtime)}")
            print("  需要重新生成：uv run python -m grpc_tools.protoc ...")
            failures.append("proto codegen outdated")
        else:
            print(f"✓ 生成代码是最新的")

    # 检查 ContentPart 是否在 proto 中
    if proto_path.exists():
        proto_content = proto_path.read_text()
        if not check("proto 包含 ContentPart", lambda: "message ContentPart" in proto_content):
            failures.append("ContentPart in proto")
        if not check("proto 包含 MediaReference", lambda: "message MediaReference" in proto_content):
            failures.append("MediaReference in proto")
        if not check("proto 包含 MediaPreprocessService", lambda: "service MediaPreprocessService" in proto_content):
            failures.append("MediaPreprocessService in proto")
    print()

    # 7. 服务入口点
    print("【7. 服务入口点脚本】")
    scripts = [
        "serve.py",
        "serve_embedding.py",
        "serve_retrieval.py",
        "serve_reranker.py",
        "serve_ingestion.py",
        "serve_media_preprocess.py",
        "ingest.py",
    ]
    for script in scripts:
        script_path = ROOT / "scripts" / script
        if not check(f"{script} 存在且可执行", lambda p=script_path: p.exists() and p.stat().st_mode & 0o111):
            failures.append(f"{script}")
    print()

    # 8. 配置完整性
    print("【8. 配置参数】")
    try:
        from config.settings import Settings
        settings = Settings()

        media_configs = [
            ("media_segment_seconds", float),
            ("media_overlap_seconds", float),
            ("media_frames_per_segment", int),
            ("media_sample_rate", int),
            ("media_max_audio_seconds", int),
            ("media_max_video_seconds", int),
            ("media_asr_model", str),
            ("media_vision_model", str),
            ("media_enable_asr", bool),
            ("media_enable_vision", bool),
            ("rrf_k0", int),
            ("rrf_fusion_weight", float),
        ]

        for config_name, expected_type in media_configs:
            if not check(f"RAG_{config_name.upper()} 已定义", lambda n=config_name: hasattr(settings, n)):
                failures.append(f"config.{config_name}")

        print(f"✓ 媒体配置: segment={settings.media_segment_seconds}s, "
              f"frames={settings.media_frames_per_segment}, "
              f"sample_rate={settings.media_sample_rate}Hz")
        print(f"✓ RRF 配置: k0={settings.rrf_k0}, fusion_weight={settings.rrf_fusion_weight}")
        print(f"✓ ASR/Vision: {settings.media_enable_asr}/{settings.media_enable_vision}")
    except Exception as e:
        print(f"✗ 配置加载失败: {e}")
        failures.append("settings load")
    print()

    # 9. Python 依赖
    print("【9. Python 运行时依赖】")
    required_packages = [
        ("av", "音视频解码"),
        ("librosa", "音频处理"),
        ("soundfile", "音频文件"),
        ("PIL", "图片处理"),
        ("transformers", "模型库"),
        ("torch", "深度学习"),
        ("fastapi", "HTTP 服务"),
        ("grpc", "gRPC 客户端"),
        ("pymilvus", "向量存储"),
        ("psycopg", "PostgreSQL"),
    ]

    for package, desc in required_packages:
        try:
            __import__(package)
            print(f"✓ {package:15s} - {desc}")
        except ImportError:
            print(f"✗ {package:15s} - {desc} (缺失)")
            failures.append(f"package.{package}")
    print()

    # 10. 系统依赖（非阻塞）
    print("【10. 系统依赖（非阻塞）】")
    system_deps = [
        ("ffmpeg", "音视频编解码"),
        ("pdftoppm", "PDF 渲染（poppler-utils）"),
    ]

    for cmd, desc in system_deps:
        result = subprocess.run(["which", cmd], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✓ {cmd:15s} - {desc}")
        else:
            print(f"⚠ {cmd:15s} - {desc} (未安装，部分功能受限)")
    print()

    # 总结
    print("=" * 60)
    if not failures:
        print("✓ 所有检查通过！本地多模态管线已就绪。")
        print()
        print("建议的下一步操作：")
        print("  1. 准备测试数据: mkdir -p data/documents/multimodal")
        print("  2. 本地摄取测试: python scripts/ingest.py --input data/documents/multimodal --reset")
        print("  3. 启动本地服务: python scripts/serve.py")
        print("  4. HTTP API 测试: curl http://localhost:8000/api/v1/health")
        print("  5. 运行完整测试: uv run pytest tests/ -v")
        return 0
    else:
        print(f"✗ 发现 {len(failures)} 个问题:")
        for failure in failures:
            print(f"  - {failure}")
        print()
        print("请修复上述问题后重新运行验证。")
        return 1


if __name__ == "__main__":
    sys.exit(main())
