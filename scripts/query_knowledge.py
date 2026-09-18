"""Interactive Dify external knowledge API probe; uses the running HTTP service."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KNOWLEDGE_ID = "fluffos"
DEFAULT_TOP_K = 3
DEFAULT_SCORE_THRESHOLD = 0.0
DEFAULT_TIMEOUT = 120.0
DEFAULT_PREVIEW_CHARS = 1200


class ProbeError(Exception):
    pass


def positive_int(value):
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("必须为正整数") from exc
    if result < 1:
        raise argparse.ArgumentTypeError("必须为正整数")
    return result


def score_value(value):
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("必须为 0 到 1 之间的数值") from exc
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise argparse.ArgumentTypeError("必须为 0 到 1 之间的数值")
    return result


def positive_seconds(value):
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("必须为有限正数") from exc
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("必须为有限正数")
    return result


def retrieval_url(value):
    try:
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError
        parsed.port  # Validate malformed ports before making a request.
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "请提供有效的 HTTP(S) 服务地址，不包含密钥或查询参数"
        ) from exc
    value = value.rstrip("/")
    return value if value.endswith("/retrieval") else value + "/retrieval"


def build_parser():
    parser = argparse.ArgumentParser(
        description="模拟 Dify 外部知识库召回；不传 --query 时进入交互模式。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--url",
        type=retrieval_url,
        default=os.getenv("DIFY_KNOWLEDGE_API_URL")
        or f"http://127.0.0.1:{os.getenv('PORT', '8080')}",
        help="服务基础地址或完整 /retrieval 地址",
    )
    parser.add_argument("--knowledge-id", default=DEFAULT_KNOWLEDGE_ID, help="外部知识库 ID")
    parser.add_argument("-q", "--query", help="单次查询；省略则连续输入问题")
    parser.add_argument("--top-k", type=positive_int, default=DEFAULT_TOP_K, help="最多返回条数")
    parser.add_argument(
        "--score-threshold",
        "--score",
        type=score_value,
        default=DEFAULT_SCORE_THRESHOLD,
        help="最低分数阈值，0 表示不过滤",
    )
    parser.add_argument(
        "--timeout", type=positive_seconds, default=DEFAULT_TIMEOUT, help="请求超时秒数"
    )
    parser.add_argument("--full", action="store_true", help="显示完整正文，默认每条预览 1200 字符")
    parser.add_argument(
        "--json", action="store_true", help="单次查询输出完整响应 JSON，方便保存和比较"
    )
    return parser


def retrieve(client, args, api_key, query):
    payload = {
        "knowledge_id": args.knowledge_id,
        "query": query,
        "retrieval_setting": {"top_k": args.top_k, "score_threshold": args.score_threshold},
    }
    try:
        response = client.post(
            args.url, headers={"Authorization": f"Bearer {api_key}"}, json=payload
        )
    except httpx.TimeoutException as exc:
        raise ProbeError(f"请求超时（{args.timeout:g} 秒）；可用 --timeout 增加等待时间。") from exc
    except httpx.RequestError as exc:
        raise ProbeError("无法连接知识库服务；请确认服务已启动、--url 正确且网络可达。") from exc
    try:
        data = response.json()
    except ValueError as exc:
        raise ProbeError(f"HTTP {response.status_code}：服务未返回有效 JSON。") from exc
    if response.status_code != 200:
        detail = data if isinstance(data, dict) else {}
        message = str(detail.get("error_msg", "服务请求失败")).replace(api_key, "[REDACTED]")
        code = detail.get("error_code", "unknown")
        raise ProbeError(f"HTTP {response.status_code} | error_code={code} | {message}")
    records = data.get("records") if isinstance(data, dict) else None
    if not isinstance(records, list):
        raise ProbeError("HTTP 200，但响应缺少 records 数组。")
    for record in records:
        if not isinstance(record, dict):
            raise ProbeError("服务返回了无效的记录对象。")
        score = record.get("score")
        if (
            not isinstance(record.get("content"), str)
            or not isinstance(record.get("title"), str)
            or not isinstance(record.get("metadata"), dict)
            or isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ProbeError("记录格式不符合预期：需要正文、标题、0 到 1 的分数和对象类型元数据。")
    return data


def show_results(data, elapsed, full):
    records = data["records"]
    print(f"\n命中 {len(records)} 条 | HTTP 200 | 耗时 {elapsed:.2f} 秒")
    if not records:
        print("没有达到当前条件的结果；可以降低分数阈值后再试。")
    for index, record in enumerate(records, 1):
        print(f"\n[{index}] score={record['score']:.6f} | {record['title']}")
        print("metadata: " + json.dumps(record["metadata"], ensure_ascii=False))
        content = record["content"]
        print(f"正文（{len(content)} 字符）：")
        print(content if full else content[:DEFAULT_PREVIEW_CHARS])
        if not full and len(content) > DEFAULT_PREVIEW_CHARS:
            print("……仅显示前 1200 字符；用 --full 或 --json 查看完整返回正文。")


def execute_query(client, args, api_key, query):
    started = time.perf_counter()
    data = retrieve(client, args, api_key, query)
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        show_results(data, time.perf_counter() - started, args.full)


def main(argv=None):
    # Do not override environment variables or print credentials.
    load_dotenv(ROOT / ".env", override=False)
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.knowledge_id.strip():
        parser.error("--knowledge-id 不能为空")
    if args.query is not None and not args.query.strip():
        parser.error("--query 不能为空")
    if args.json and args.query is None:
        parser.error("--json 需要配合 --query 使用")
    api_key = os.getenv("DIFY_API_KEY", "").strip()
    if not api_key:
        print("缺少 DIFY_API_KEY，请在项目 .env 或环境变量中设置。", file=sys.stderr)
        return 2
    if not args.json:
        print(f"接口：{args.url} | 知识库：{args.knowledge_id}")
        print(f"Top K：{args.top_k} | Score threshold：{args.score_threshold:g}")
    try:
        with httpx.Client(timeout=args.timeout, follow_redirects=False) as client:
            if args.query is not None:
                execute_query(client, args, api_key, args.query)
                return 0
            print("输入问题后回车；/top_k 5、/score 0.3 可调整参数；/quit 退出。")
            while True:
                try:
                    query = input("\n查询> ").strip()
                except EOFError:
                    return 0
                if not query:
                    continue
                if query in {"/quit", "/exit", "退出"}:
                    return 0
                command, _, value = query.partition(" ")
                if command in {"/top_k", "/score"}:
                    try:
                        if command == "/top_k":
                            args.top_k = positive_int(value)
                        else:
                            args.score_threshold = score_value(value)
                        print(f"Top K：{args.top_k} | Score threshold：{args.score_threshold:g}")
                    except argparse.ArgumentTypeError as exc:
                        print(f"参数错误：{exc}", file=sys.stderr)
                    continue
                try:
                    execute_query(client, args, api_key, query)
                except ProbeError as exc:
                    print(f"召回失败：{exc}", file=sys.stderr)
    except ProbeError as exc:
        print(f"召回失败：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已退出。", file=sys.stderr)
        return 130


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
