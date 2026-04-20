import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split

def clean_section_info(info_str):
    if pd.isna(info_str):
        return "Unknown"
    try:
        # info_str is often a JSON string like '{"Introduction": 2011}'
        info_dict = json.loads(info_str)
        if not info_dict:
            return "Unknown"
        # Return the section with the highest character count or just the first one
        return max(info_dict, key=info_dict.get)
    except Exception:
        return "Unknown"

def main():
    input_path = "data/raw/ACT2/ACT2_dataset.tsv"
    out_dir = "data/processed/act2"
    os.makedirs(out_dir, exist_ok=True)
    
    print(f"Loading ACT2 dataset from {input_path}...")
    df = pd.read_csv(input_path, sep='\t')
    
    # Extract only what we need plus a few useful metadata columns
    # We map 'citation_influence_label' to 'label' directly (1: INFLUENTIAL, 0: INCIDENTAL)
    records = []
    for _, row in df.iterrows():
        section = clean_section_info(row.get("section_info"))
        
        records.append({
            "unique_id": row.get("unique_id"),
            "string": row.get("citation_context", ""),
            "sectionName": section,
            "cited_abstract": row.get("cited_abstract", ""),
            "citing_abstract": row.get("citing_abstract", ""),
            "direct_citations": int(row.get("direct_citations", 1)) if pd.notna(row.get("direct_citations")) else 1,
            "co_mentions": int(row.get("co_mentions", 0)) if pd.notna(row.get("co_mentions")) else 0,
            "isKeyCitation": bool(row.get("citation_influence_label", 0)),
            "function_label": int(row.get("citation_class_label", 0)) if pd.notna(row.get("citation_class_label")) else 0
        })
        
    df_clean = pd.DataFrame(records)
    
    # 80/10/10 stratified split
    df_train_val, df_test = train_test_split(
        df_clean, test_size=0.1, stratify=df_clean["isKeyCitation"], random_state=42
    )
    df_train, df_val = train_test_split(
        df_train_val, test_size=0.11111, stratify=df_train_val["isKeyCitation"], random_state=42
    ) # 0.11111 * 0.9 = ~0.1
    
    print(f"Split sizes -> Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}")
    print(f"Train KeyRatio: {df_train['isKeyCitation'].mean():.2%}")
    print(f"Val   KeyRatio: {df_val['isKeyCitation'].mean():.2%}")
    print(f"Test  KeyRatio: {df_test['isKeyCitation'].mean():.2%}")
    
    # Save JSONL
    df_train.to_json(os.path.join(out_dir, "act2_train.jsonl"), orient="records", lines=True)
    df_val.to_json(os.path.join(out_dir, "act2_val.jsonl"), orient="records", lines=True)
    df_test.to_json(os.path.join(out_dir, "act2_test.jsonl"), orient="records", lines=True)
    print(f"Saved JSONL splits to {out_dir}/")

if __name__ == "__main__":
    main()
