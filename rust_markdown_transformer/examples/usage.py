"""rust_markdown_transformer Python 바인딩 사용 예제 (0.2).

설치:
    pip install rust_markdown_transformer
    # 소스에서: pip install maturin && maturin develop --release

실행:
    python examples/usage.py <문서경로>
"""

import json
import sys

import rust_markdown_transformer as rmt


def main() -> None:
    if len(sys.argv) < 2:
        print(f"버전: {rmt.__version__}")
        print(f"지원 파서: {rmt.supported_parsers()}")
        print("사용법: python examples/usage.py <문서경로>")
        return

    path = sys.argv[1]
    print(f"지원 여부: {rmt.is_supported(path)}")

    # 1) 포맷 무관 → Markdown (base64 이미지는 대체문만)
    md = rmt.convert_to_markdown(path, images="placeholder")
    print("\n===== Markdown (앞 500자) =====")
    print(md[:500])

    # 2) 벡터 DB 적재용 청크: 상한은 최종 문자열 기준으로 보장되고, 쪽 번호와 헤딩 문맥이 붙는다.
    chunks = json.loads(rmt.convert_to_chunks(path, max_tokens=512, overlap=64, heading_context=True))
    print(f"\n===== Chunks: {len(chunks)}개 =====")
    for c in chunks[:3]:
        print(f"  #{c['index']} path={c['heading_path']} pages={c.get('page_start')}-{c.get('page_end')} tokens={c['token_count']}")

    # 3) IR JSON: 변환 중 생략·손실된 내용은 diagnostics 에 남는다.
    ir = json.loads(rmt.convert_to_ir_json(path))
    for d in ir.get("diagnostics", []):
        print(f"  진단 [{d['code']}] {d['message']}")

    # 4) 업로드 처리: 파일을 쓰지 않고 bytes 로
    with open(path, "rb") as f:
        md2 = rmt.convert_bytes_to_markdown(f.read(), filename=path, images="omit")
    print(f"\nbytes 변환 길이: {len(md2)}")


if __name__ == "__main__":
    main()
