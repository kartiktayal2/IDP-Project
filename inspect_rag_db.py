
"""List indexed PO records currently stored in the IDP ChromaDB database.
"""

from pathlib import Path
from datetime import datetime
import argparse
import chromadb


def main():
    parser = argparse.ArgumentParser(
        description="List indexed PO records from the IDP ChromaDB database."
    )
    parser.add_argument(
        "--db", default="./rag_store",
        help="ChromaDB persistent directory (default: ./rag_store)"
    )
    parser.add_argument(
        "--collection", default="idp_purchase_orders",
        help="ChromaDB collection name"
    )
    parser.add_argument(
        "--output",
        help="Optional path to save the report as a plain text file"
    )
    args = parser.parse_args()

    db_path = Path(args.db).expanduser().resolve()

    if not db_path.is_dir():
        raise SystemExit(f"ChromaDB directory not found: {db_path}")

    client = chromadb.PersistentClient(path=str(db_path))

    try:
        collection = client.get_collection(args.collection)
    except Exception as exc:
        raise SystemExit(
            f"Collection '{args.collection}' not found: {exc}"
        )

    data = collection.get(include=["metadatas"])

    records = {}

    for metadata in data["metadatas"]:
        metadata = metadata or {}

        record_id = metadata.get("record_id")
        if not record_id:
            continue

        if record_id not in records:
            records[record_id] = {
                "source_file": metadata.get("source_file", "Unknown"),
                "template_key": metadata.get("template_key", "Unknown"),
                "extraction_file": metadata.get(
                    "extraction_file",
                    "Not stored (old record)"
                ),
                "chunks": 0,
            }

        records[record_id]["chunks"] += 1

    lines = [
        "IDP — INDEXED PO RECORDS",
        f"Database: {db_path}",
        f"Collection: {args.collection}",
        f"Indexed PO records: {len(records)}",
        f"Total chunks: {len(data['ids'])}",
        "-" * 70,
    ]

    if not records:
        lines.append("No indexed PO records found.")
    else:
        for i, (record_id, details) in enumerate(
            sorted(records.items()), 1
        ):
            lines.append(f"{i}. Source PDF: {details['source_file']}")
            lines.append(f"   Record ID: {record_id}")
            lines.append(f"   Template key: {details['template_key']}")
            lines.append(f"   Extraction TXT: {details['extraction_file']}")
            lines.append(f"   Chunks: {details['chunks']}")
            lines.append("")

    lines.append("-" * 70)
    lines.append("This report reads ChromaDB; it does not modify the database.")

    report = "\n".join(lines)
    print(report)

    if args.output:
        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report + "\n", encoding="utf-8")
        print(f"\nSaved report to: {output}")


if __name__ == "__main__":
    main()
