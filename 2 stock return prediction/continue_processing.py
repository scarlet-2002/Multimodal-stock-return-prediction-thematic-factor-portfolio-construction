"""
继续处理现有结果的辅助脚本
将已有的parquet文件转换为checkpoint格式，然后继续处理
"""

import pandas as pd
from pathlib import Path
import json
from datetime import datetime

def convert_existing_to_checkpoint(existing_file: str,
                                   output_dir: str = 'processed_data',
                                   output_filename: str = 'stock_data_with_embeddings.parquet'):
    """
    将已有的处理结果转换为checkpoint格式，以便继续处理
    
    Args:
        existing_file: 现有的包含embedding的parquet文件路径
        output_dir: 输出目录
        output_filename: 最终输出文件名
    """
    print("="*70)
    print("Converting Existing Results to Checkpoint Format")
    print("="*70)
    
    # 读取现有文件
    print(f"\n1. Loading existing file: {existing_file}")
    df_existing = pd.read_parquet(existing_file)
    print(f"   ✓ Loaded {len(df_existing)} rows")
    
    # 筛选出已经有embedding的样本
    df_processed = df_existing[df_existing['image_embedding'].notna()].copy()
    print(f"\n2. Found {len(df_processed)} samples with embeddings")
    
    # 只保留需要的列
    df_embeddings = df_processed[['Date', 'Ticker', 'image_embedding']].copy()
    
    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 保存为checkpoint
    checkpoint_file = output_path / f"checkpoint_{output_filename}"
    df_embeddings.to_parquet(checkpoint_file, index=False)
    print(f"\n3. Saved checkpoint: {checkpoint_file}")
    print(f"   ✓ {len(df_embeddings)} samples")
    
    # 创建进度文件
    progress_file = output_path / f"progress_{output_filename.replace('.parquet', '.json')}"
    
    # 需要知道总样本数才能创建准确的进度
    # 这里我们记录已处理的数量
    progress = {
        'processed_idx': len(df_embeddings),
        'total_samples': len(df_existing),  # 这是一个估计值
        'batch_idx': 0,
        'total_batches': 0,
        'timestamp': datetime.now().isoformat(),
        'failed_count': 0,
        'failed_samples': [],
        'note': 'Converted from existing file'
    }
    
    with open(progress_file, 'w') as f:
        json.dump(progress, f, indent=2)
    
    print(f"\n4. Created progress file: {progress_file}")
    print(f"   ✓ Processed: {len(df_embeddings)} samples")
    
    print("\n" + "="*70)
    print("✅ Conversion complete!")
    print("="*70)
    print("\nNow you can use the smart resume pipeline:")
    print("  pipeline.process_dataframe_smart_resume(...)")
    print("\nIt will automatically continue from where you left off!")
    print("="*70 + "\n")
    
    return checkpoint_file, progress_file


def check_existing_progress(existing_file: str):
    """
    检查现有文件的处理进度
    """
    print("="*70)
    print("Checking Existing File")
    print("="*70)
    
    df = pd.read_parquet(existing_file)
    
    total = len(df)
    with_embedding = len(df[df['image_embedding'].notna()])
    without_embedding = total - with_embedding
    
    print(f"\n📊 File: {existing_file}")
    print(f"  Total samples: {total}")
    print(f"  With embedding: {with_embedding} ({100*with_embedding/total:.2f}%)")
    print(f"  Without embedding: {without_embedding} ({100*without_embedding/total:.2f}%)")
    
    if without_embedding > 0:
        print(f"\n💡 You can continue processing the {without_embedding} remaining samples!")
    else:
        print(f"\n✅ All samples have embeddings!")
    
    print("="*70 + "\n")
    
    return {
        'total': total,
        'processed': with_embedding,
        'remaining': without_embedding
    }


