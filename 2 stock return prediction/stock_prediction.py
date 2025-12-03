import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 第一部分：数据加载与预处理
# ============================================================================

# class StockPredictionPipeline:
#     def __init__(self, 
#                  df_text_embedding,
#                  df_image_embedding,
#                  df_traditional_factors,
#                  stock_price_folder='full_history'):
#         """
#         初始化预测Pipeline
        
#         Parameters:
#         -----------
#         df_text_embedding : DataFrame
#             SEC文件embedding，包含ticker, date, quarter等
#         df_image_embedding : DataFrame
#             图像embedding，包含ticker, date, embed_1到embed_1024
#         df_traditional_factors : DataFrame
#             传统因子数据
#         stock_price_folder : str
#             股价数据文件夹路径
#         """
#         self.df_text = df_text_embedding.copy()
#         self.df_image = df_image_embedding.copy()
#         self.df_factors = df_traditional_factors.copy()
#         self.stock_folder = stock_price_folder
        
#         # 提取embedding列
#         self.text_embed_cols = ['embedding']  # 3072维
#         self.image_embed_cols = [f'embed_{i}' for i in range(1, 1025)]  # 1024维
        
#         # 传统因子列（所有以_z结尾的标准化因子）
#         self.factor_cols = [col for col in df_traditional_factors.columns 
#                            if col.endswith('_z') or col.endswith('_score')]
        
#         print(f"Pipeline初始化:")
#         print(f"  Text embedding维度: 3072")
#         print(f"  Image embedding维度: {len(self.image_embed_cols)}")
#         print(f"  Traditional factors数量: {len(self.factor_cols)}")
    
#     def load_stock_prices(self, start_date=None, end_date=None, tickers=None):
#         """
#         加载所有股票的价格数据并拼接成一个大的DataFrame
        
#         Parameters:
#         -----------
#         start_date : str or datetime, optional
#             开始日期，如果为None则加载所有日期
#         end_date : str or datetime, optional
#             结束日期，如果为None则加载所有日期
#         tickers : list, optional
#             指定要加载的股票列表，如果为None则加载文件夹中所有股票
            
#         Returns:
#         --------
#         DataFrame : 包含所有股票价格数据的DataFrame
#             列: ticker, date, open, high, low, close, volume, adjclose, return_1d
#         """
#         import os
#         import glob
        
#         # 转换日期格式
#         if start_date is not None:
#             start_date = pd.to_datetime(start_date)
#         if end_date is not None:
#             end_date = pd.to_datetime(end_date)
        
#         # 获取所有CSV文件
#         all_files = glob.glob(os.path.join(self.stock_folder, "*.csv"))
        
#         if len(all_files) == 0:
#             print(f"警告: {self.stock_folder} 文件夹中没有找到CSV文件")
#             return pd.DataFrame()
        
#         print(f"找到 {len(all_files)} 个股票数据文件")
        
#         # 如果指定了tickers，只加载这些股票
#         if tickers is not None:
#             ticker_set = set(tickers)
#             all_files = [f for f in all_files 
#                         if os.path.basename(f).replace('.csv', '') in ticker_set]
#             print(f"根据ticker列表筛选后: {len(all_files)} 个文件")
        
#         # 读取并拼接所有数据
#         all_data = []
#         failed_files = []
        
#         for file_path in all_files:
#             try:
#                 # 从文件名提取ticker
#                 ticker = os.path.basename(file_path).replace('.csv', '')
                
#                 # 读取数据
#                 df = pd.read_csv(file_path)
                
#                 # 添加ticker列
#                 df['ticker'] = ticker
                
#                 # 转换日期
#                 df['date'] = pd.to_datetime(df['date'])
                
#                 # 按日期排序
#                 df = df.sort_values('date')
                
#                 # 日期范围筛选
#                 if start_date is not None:
#                     df = df[df['date'] >= start_date]
#                 if end_date is not None:
#                     df = df[df['date'] <= end_date]
                
#                 # 如果筛选后还有数据，才添加
#                 if len(df) > 0:
#                     all_data.append(df)
                
#             except Exception as e:
#                 failed_files.append((ticker, str(e)))
        
#         # 汇总失败信息
#         if failed_files:
#             print(f"\n警告: {len(failed_files)} 个文件加载失败:")
#             for ticker, error in failed_files[:5]:  # 只显示前5个
#                 print(f"  - {ticker}: {error}")
#             if len(failed_files) > 5:
#                 print(f"  ... 还有 {len(failed_files)-5} 个文件失败")
        
#         # 拼接所有数据
#         if len(all_data) == 0:
#             print("错误: 没有成功加载任何数据")
#             return pd.DataFrame()
        
#         combined_df = pd.concat(all_data, ignore_index=True)
        
#         # 最终排序
#         combined_df = combined_df.sort_values(['ticker', 'date']).reset_index(drop=True)
        
#         print(f"\n成功加载股价数据:")
#         print(f"  股票数量: {combined_df['ticker'].nunique()}")
#         print(f"  数据点总数: {len(combined_df)}")
#         print(f"  日期范围: {combined_df['date'].min()} 到 {combined_df['date'].max()}")
        
#         return combined_df
    
#     def build_dataset(self, start_date, end_date, tickers=None):
#         start_date = pd.to_datetime(start_date)
#         end_date = pd.to_datetime(end_date)
        
#         print("="*70)
#         print("开始构建数据集（使用merge方式）")
#         print("="*70)
        
#         # Step 1: Image数据
#         print("\n[1/5] 准备Image Embedding数据...")
#         df_img = self.df_image.copy()
#         df_img['date'] = pd.to_datetime(df_img['date'])
#         df_img = df_img[(df_img['date'] >= start_date) & (df_img['date'] <= end_date)]
#         if tickers is not None:
#             df_img = df_img[df_img['ticker'].isin(tickers)]
#         print(f"  Image数据: {len(df_img)} 条记录, {df_img['ticker'].nunique()} 只股票")
        
#         # Step 2: Text数据（分组merge_asof）
#         print("\n[2/5] 准备Text Embedding数据（SEC文件，向前填充）...")
#         df_txt = self.df_text.copy()
#         df_txt['date'] = pd.to_datetime(df_txt['date'])
#         df_txt = df_txt.rename(columns={'date': 'sec_file_date'})
#         df_txt = df_txt[df_txt['sec_file_date'] <= end_date]
#         if tickers is not None:
#             df_txt = df_txt[df_txt['ticker'].isin(tickers)]
        
#         df_img_sorted = df_img.sort_values(['ticker', 'date']).reset_index(drop=True)
#         df_txt_sorted = df_txt[['ticker', 'sec_file_date', 'embedding']].sort_values(['ticker', 'sec_file_date']).reset_index(drop=True)
        
#         print(f"  使用分组merge_asof进行向前填充...")
#         merged_results = []
#         for i, ticker in enumerate(df_img_sorted['ticker'].unique()):
#             if (i + 1) % 50 == 0:
#                 print(f"    处理中... {i+1}/{len(df_img_sorted['ticker'].unique())}")
            
#             img_ticker = df_img_sorted[df_img_sorted['ticker'] == ticker].copy()
#             txt_ticker = df_txt_sorted[df_txt_sorted['ticker'] == ticker].copy()
            
#             if len(txt_ticker) == 0:
#                 continue
            
#             img_for_merge = img_ticker.drop(columns=['ticker'])
#             txt_for_merge = txt_ticker.drop(columns=['ticker'])
            
#             merged_ticker = pd.merge_asof(
#                 img_for_merge.sort_values('date'),
#                 txt_for_merge.sort_values('sec_file_date'),
#                 left_on='date',
#                 right_on='sec_file_date',
#                 direction='backward'
#             )
#             merged_ticker['ticker'] = ticker
#             merged_results.append(merged_ticker)
        
#         df_merged = pd.concat(merged_results, ignore_index=True)
#         df_merged = df_merged.rename(columns={'embedding': 'text_embedding', 'quarter': 'sec_quarter'})
        
#         # Step 3: Factors
#         print("\n[3/5] 合并Traditional Factors...")
#         df_merged = df_merged.merge(
#             self.df_factors[['ticker'] + self.factor_cols],
#             on='ticker',
#             how='left'
#         )
#         df_merged = df_merged.dropna(subset=self.factor_cols[:3])
        
#         # Step 4: 股价
#         print("\n[4/5] 加载股价数据...")
#         extended_end = end_date + pd.Timedelta(days=10)
#         stock_prices = self.load_stock_prices(start_date=start_date, end_date=extended_end, tickers=df_merged['ticker'].unique())
        
#         stock_prices = stock_prices.sort_values(['ticker', 'date'])
#         stock_prices['next_date'] = stock_prices.groupby('ticker')['date'].shift(-1)
#         stock_prices['next_close'] = stock_prices.groupby('ticker')['close'].shift(-1)
#         stock_prices['target_return'] = (stock_prices['next_close'] - stock_prices['close']) / stock_prices['close']
        
#         df_merged = df_merged.merge(
#             stock_prices[['ticker', 'date', 'target_return', 'next_date', 'close']],
#             on=['ticker', 'date'],
#             how='left'
#         )
#         df_merged = df_merged.dropna(subset=['target_return'])
        
#         # Step 5: 整理
#         print("\n[5/5] 整理最终数据...")
#         df_merged['image_embedding'] = list(df_merged[self.image_embed_cols].values)
#         df_merged['traditional_factors'] = list(df_merged[self.factor_cols].values)
        
#         final_cols = ['ticker', 'date', 'next_date', 'close', 'text_embedding', 'image_embedding', 'traditional_factors', 'target_return', 'sec_file_date', 'sec_quarter']
#         df_final = df_merged[final_cols].sort_values(['ticker', 'date']).reset_index(drop=True)
        
#         print(f"\n最终: {len(df_final)} 条记录, {df_final['ticker'].nunique()} 只股票")
#         return df_final

class StockPredictionPipeline:
    def __init__(self, 
                 df_text_embedding,
                 df_image_embedding,
                 df_traditional_factors,
                 stock_price_folder='full_history'):
        """
        初始化预测Pipeline
        
        Parameters:
        -----------
        df_text_embedding : DataFrame
            SEC文件embedding，包含ticker, date, embedding等
        df_image_embedding : DataFrame
            历史returns数据，包含ticker, date, return_t0到return_t13
        df_traditional_factors : DataFrame
            传统因子数据
        stock_price_folder : str
            股价数据文件夹路径
        """
        self.df_text = df_text_embedding.copy()
        self.df_history = df_image_embedding.copy()  # 改名：历史returns
        self.df_factors = df_traditional_factors.copy()
        self.stock_folder = stock_price_folder
        
        # 提取embedding和return列
        self.text_embed_cols = ['embedding']  # text embedding列名
        self.return_cols = [col for col in df_image_embedding.columns 
                           if col.startswith('return_t')]  # 自动检测return列
        
        # 传统因子列（所有以_z结尾的标准化因子）
        self.factor_cols = [col for col in df_traditional_factors.columns 
                           if col.endswith('_z') or col.endswith('_score')]
        
        print(f"Pipeline初始化:")
        print(f"  Text embedding维度: 3072")
        print(f"  历史Returns特征数: {len(self.return_cols)}")
        print(f"  Traditional factors数量: {len(self.factor_cols)}")
    
    def load_stock_prices(self, start_date=None, end_date=None, tickers=None):
        """
        加载所有股票的价格数据并拼接成一个大的DataFrame
        
        Parameters:
        -----------
        start_date : str or datetime, optional
            开始日期，如果为None则加载所有日期
        end_date : str or datetime, optional
            结束日期，如果为None则加载所有日期
        tickers : list, optional
            指定要加载的股票列表，如果为None则加载文件夹中所有股票
            
        Returns:
        --------
        DataFrame : 包含所有股票价格数据的DataFrame
            列: ticker, date, open, high, low, close, volume, adjclose, return_1d
        """
        import os
        import glob
        
        # 转换日期格式
        if start_date is not None:
            start_date = pd.to_datetime(start_date)
        if end_date is not None:
            end_date = pd.to_datetime(end_date)
        
        # 获取所有CSV文件
        all_files = glob.glob(os.path.join(self.stock_folder, "*.csv"))
        
        if len(all_files) == 0:
            print(f"警告: {self.stock_folder} 文件夹中没有找到CSV文件")
            return pd.DataFrame()
        
        print(f"找到 {len(all_files)} 个股票数据文件")
        
        # 如果指定了tickers，只加载这些股票
        if tickers is not None:
            ticker_set = set(tickers)
            all_files = [f for f in all_files 
                        if os.path.basename(f).replace('.csv', '') in ticker_set]
            print(f"根据ticker列表筛选后: {len(all_files)} 个文件")
        
        # 读取并拼接所有数据
        all_data = []
        failed_files = []
        
        for file_path in all_files:
            try:
                # 从文件名提取ticker
                ticker = os.path.basename(file_path).replace('.csv', '')
                
                # 读取数据
                df = pd.read_csv(file_path)
                
                # 添加ticker列
                df['ticker'] = ticker
                
                # 转换日期
                df['date'] = pd.to_datetime(df['date'])
                
                # 按日期排序
                df = df.sort_values('date')
                
                # 日期范围筛选
                if start_date is not None:
                    df = df[df['date'] >= start_date]
                if end_date is not None:
                    df = df[df['date'] <= end_date]
                
                # 如果筛选后还有数据，才添加
                if len(df) > 0:
                    all_data.append(df)
                
            except Exception as e:
                failed_files.append((ticker, str(e)))
        
        # 汇总失败信息
        if failed_files:
            print(f"\n警告: {len(failed_files)} 个文件加载失败:")
            for ticker, error in failed_files[:5]:  # 只显示前5个
                print(f"  - {ticker}: {error}")
            if len(failed_files) > 5:
                print(f"  ... 还有 {len(failed_files)-5} 个文件失败")
        
        # 拼接所有数据
        if len(all_data) == 0:
            print("错误: 没有成功加载任何数据")
            return pd.DataFrame()
        
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # 最终排序
        combined_df = combined_df.sort_values(['ticker', 'date']).reset_index(drop=True)
        
        print(f"\n成功加载股价数据:")
        print(f"  股票数量: {combined_df['ticker'].nunique()}")
        print(f"  数据点总数: {len(combined_df)}")
        print(f"  日期范围: {combined_df['date'].min()} 到 {combined_df['date'].max()}")
        
        return combined_df
    
    def build_dataset(self, start_date, end_date, tickers=None):
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)
        
        print("="*70)
        print("开始构建数据集（历史Returns + Text Embeddings + Factors）")
        print("="*70)
        
        # Step 1: 历史Returns数据
        print("\n[1/5] 准备历史Returns数据...")
        df_hist = self.df_history.copy()
        df_hist['date'] = pd.to_datetime(df_hist['date'])
        df_hist = df_hist[(df_hist['date'] >= start_date) & (df_hist['date'] <= end_date)]
        if tickers is not None:
            df_hist = df_hist[df_hist['ticker'].isin(tickers)]
        print(f"  历史Returns数据: {len(df_hist)} 条记录, {df_hist['ticker'].nunique()} 只股票")
        
        # Step 2: Text数据（分组merge_asof）
        print("\n[2/5] 准备Text Embedding数据（SEC文件，向前填充）...")
        df_txt = self.df_text.copy()
        df_txt['date'] = pd.to_datetime(df_txt['date'])
        df_txt = df_txt.rename(columns={'date': 'sec_file_date'})
        df_txt = df_txt[df_txt['sec_file_date'] <= end_date]
        if tickers is not None:
            df_txt = df_txt[df_txt['ticker'].isin(tickers)]
        
        df_hist_sorted = df_hist.sort_values(['ticker', 'date']).reset_index(drop=True)
        df_txt_sorted = df_txt[['ticker', 'sec_file_date', 'embedding', 'form_type']].sort_values(['ticker', 'sec_file_date']).reset_index(drop=True)
        
        print(f"  使用分组merge_asof进行向前填充...")
        merged_results = []
        unique_tickers = df_hist_sorted['ticker'].unique()
        for i, ticker in enumerate(unique_tickers):
            if (i + 1) % 50 == 0:
                print(f"    处理中... {i+1}/{len(unique_tickers)}")
            
            hist_ticker = df_hist_sorted[df_hist_sorted['ticker'] == ticker].copy()
            txt_ticker = df_txt_sorted[df_txt_sorted['ticker'] == ticker].copy()
            
            if len(txt_ticker) == 0:
                continue
            
            hist_for_merge = hist_ticker.drop(columns=['ticker'])
            txt_for_merge = txt_ticker.drop(columns=['ticker'])
            
            merged_ticker = pd.merge_asof(
                hist_for_merge.sort_values('date'),
                txt_for_merge.sort_values('sec_file_date'),
                left_on='date',
                right_on='sec_file_date',
                direction='backward'
            )
            merged_ticker['ticker'] = ticker
            merged_results.append(merged_ticker)
        
        df_merged = pd.concat(merged_results, ignore_index=True)
        df_merged = df_merged.rename(columns={'embedding': 'text_embedding'})
        
        # Step 3: Factors
        print("\n[3/5] 合并Traditional Factors...")
        df_merged = df_merged.merge(
            self.df_factors[['ticker'] + self.factor_cols],
            on='ticker',
            how='left'
        )
        df_merged = df_merged.dropna(subset=self.factor_cols[:3])
        
        # Step 4: 股价（计算target）
        print("\n[4/5] 加载股价数据...")
        extended_end = end_date + pd.Timedelta(days=10)
        stock_prices = self.load_stock_prices(start_date=start_date, end_date=extended_end, tickers=df_merged['ticker'].unique())
        
        stock_prices = stock_prices.sort_values(['ticker', 'date'])
        stock_prices['next_date'] = stock_prices.groupby('ticker')['date'].shift(-1)
        stock_prices['next_close'] = stock_prices.groupby('ticker')['close'].shift(-1)
        stock_prices['target_return'] = (stock_prices['next_close'] - stock_prices['close']) / stock_prices['close']
        
        df_merged = df_merged.merge(
            stock_prices[['ticker', 'date', 'target_return', 'next_date', 'close']],
            on=['ticker', 'date'],
            how='left'
        )
        df_merged = df_merged.dropna(subset=['target_return'])
        
        # Step 5: 整理
        print("\n[5/5] 整理最终数据...")
        df_merged['historical_returns'] = list(df_merged[self.return_cols].values)
        df_merged['traditional_factors'] = list(df_merged[self.factor_cols].values)
        
        final_cols = ['ticker', 'date', 'next_date', 'close', 'text_embedding', 
                      'historical_returns', 'traditional_factors', 'target_return', 
                      'sec_file_date', 'form_type']
        df_final = df_merged[final_cols].sort_values(['ticker', 'date']).reset_index(drop=True)
        
        print(f"\n最终: {len(df_final)} 条记录, {df_final['ticker'].nunique()} 只股票")
        return df_final
# ============================================================================
# 第二部分：PCA降维分析
# ============================================================================

def analyze_pca_dimensions(embeddings, embedding_type='image', variance_threshold=0.95):
    """
    分析PCA降维效果
    
    Parameters:
    -----------
    embeddings : array-like
        embedding矩阵 (n_samples, n_features)
    embedding_type : str
        'image' 或 'text'
    variance_threshold : float
        保留的方差比例
        
    Returns:
    --------
    dict : PCA分析结果
    """
    print(f"\n{'='*60}")
    print(f"{embedding_type.upper()} Embedding PCA分析")
    print(f"{'='*60}")
    print(f"原始维度: {embeddings.shape[1]}")
    
    # 标准化
    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)
    
    # 完整PCA分析
    pca_full = PCA()
    pca_full.fit(embeddings_scaled)
    
    # 计算累积方差解释比例
    cumsum_variance = np.cumsum(pca_full.explained_variance_ratio_)
    
    # 找到达到variance_threshold所需的维度
    n_components = np.argmax(cumsum_variance >= variance_threshold) + 1
    
    print(f"\n保留{variance_threshold*100}%方差需要的维度: {n_components}")
    print(f"压缩比例: {n_components/embeddings.shape[1]*100:.2f}%")
    
    # 展示不同维度下的方差解释
    thresholds = [0.80, 0.85, 0.90, 0.95, 0.99]
    print(f"\n不同方差阈值所需维度:")
    for threshold in thresholds:
        n_comp = np.argmax(cumsum_variance >= threshold) + 1
        print(f"  {threshold*100}%方差: {n_comp}维 "
              f"(压缩到原来的{n_comp/embeddings.shape[1]*100:.1f}%)")
    
    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 累积方差图
    axes[0].plot(range(1, len(cumsum_variance)+1), cumsum_variance, 'b-')
    axes[0].axhline(y=variance_threshold, color='r', linestyle='--', 
                    label=f'{variance_threshold*100}% variance')
    axes[0].axvline(x=n_components, color='g', linestyle='--', 
                    label=f'{n_components} components')
    axes[0].set_xlabel('Number of Components')
    axes[0].set_ylabel('Cumulative Explained Variance')
    axes[0].set_title(f'{embedding_type.capitalize()} Embedding: Cumulative Variance')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 前50个成分的方差贡献
    n_show = min(50, len(pca_full.explained_variance_ratio_))
    axes[1].bar(range(1, n_show+1), pca_full.explained_variance_ratio_[:n_show])
    axes[1].set_xlabel('Component Number')
    axes[1].set_ylabel('Explained Variance Ratio')
    axes[1].set_title(f'{embedding_type.capitalize()} Embedding: Top {n_show} Components')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'./pic/{embedding_type}_pca_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 执行降维
    pca_reduced = PCA(n_components=n_components)
    embeddings_reduced = pca_reduced.fit_transform(embeddings_scaled)
    
    return {
        'pca_model': pca_reduced,
        'scaler': scaler,
        'reduced_embeddings': embeddings_reduced,
        'n_components': n_components,
        'explained_variance_ratio': pca_reduced.explained_variance_ratio_,
        'cumsum_variance': cumsum_variance[:n_components]
    }

# ============================================================================
# 第三部分：正交化处理
# ============================================================================

def orthogonalize_embeddings(image_reduced, text_reduced, traditional_factors, 
                             method='ridge', alpha=1.0):
    """
    正交化embeddings，去除与传统因子的重叠信息
    
    Parameters:
    -----------
    image_reduced : np.ndarray
        降维后的image embedding (n_samples, n_image_features)
    text_reduced : np.ndarray
        降维后的text embedding (n_samples, n_text_features)
    traditional_factors : np.ndarray
        传统因子 (n_samples, n_trad_features)
    method : str
        'ridge' or 'lasso'
    alpha : float
        正则化强度
        
    Returns:
    --------
    dict with:
        - image_ortho: 正交化后的image embedding
        - text_ortho: 正交化后的text embedding
        - image_predicted_by_trad: image被traditional预测的部分
        - text_predicted_by_trad: text被traditional预测的部分
        - image_predicted_by_text_trad: image被text+traditional预测的部分
        - text_predicted_by_image_trad: text被image+traditional预测的部分
    """
    
    print("开始正交化...")
    print(f"Image shape: {image_reduced.shape}")
    print(f"Text shape: {text_reduced.shape}")
    print(f"Traditional factors shape: {traditional_factors.shape}")
    
    # 标准化传统因子
    scaler_trad = StandardScaler()
    trad_scaled = scaler_trad.fit_transform(traditional_factors)
    
    # 初始化结果数组
    image_orthogonal = np.zeros_like(image_reduced)
    text_orthogonal = np.zeros_like(text_reduced)
    
    image_pred_by_trad = np.zeros_like(image_reduced)
    text_pred_by_trad = np.zeros_like(text_reduced)
    
    # 选择模型
    ModelClass = Ridge if method == 'ridge' else Lasso
    
    print(f"\n1. 使用Traditional因子预测Image...")
    # 对image的每一列进行正交化
    for i in range(image_reduced.shape[1]):
        if (i + 1) % 10 == 0:
            print(f"  处理 Image feature {i+1}/{image_reduced.shape[1]}")
        
        model = ModelClass(alpha=alpha)
        
        # 修复：确保输入是2D数组
        X = trad_scaled
        y = image_reduced[:, i]
        
        # 检查并移除NaN
        valid_mask = ~(np.isnan(y) | np.isnan(X).any(axis=1))
        if valid_mask.sum() < len(y):
            print(f"  Warning: {len(y) - valid_mask.sum()} NaN values found in feature {i}")
        
        X_valid = X[valid_mask]
        y_valid = y[valid_mask]
        
        try:
            model.fit(X_valid, y_valid)
            predicted = model.predict(X)
            image_pred_by_trad[:, i] = predicted
            image_orthogonal[:, i] = image_reduced[:, i] - predicted
        except Exception as e:
            print(f"  Error in feature {i}: {e}")
            # 如果失败，保留原始值
            image_orthogonal[:, i] = image_reduced[:, i]
            image_pred_by_trad[:, i] = 0
    
    print(f"\n2. 使用Traditional因子预测Text...")
    # 对text的每一列进行正交化
    for i in range(text_reduced.shape[1]):
        if (i + 1) % 10 == 0:
            print(f"  处理 Text feature {i+1}/{text_reduced.shape[1]}")
        
        model = ModelClass(alpha=alpha)
        
        X = trad_scaled
        y = text_reduced[:, i]
        
        # 检查并移除NaN
        valid_mask = ~(np.isnan(y) | np.isnan(X).any(axis=1))
        if valid_mask.sum() < len(y):
            print(f"  Warning: {len(y) - valid_mask.sum()} NaN values found in feature {i}")
        
        X_valid = X[valid_mask]
        y_valid = y[valid_mask]
        
        try:
            model.fit(X_valid, y_valid)
            predicted = model.predict(X)
            text_pred_by_trad[:, i] = predicted
            text_orthogonal[:, i] = text_reduced[:, i] - predicted
        except Exception as e:
            print(f"  Error in feature {i}: {e}")
            text_orthogonal[:, i] = text_reduced[:, i]
            text_pred_by_trad[:, i] = 0
    
    # 3. 使用Text+Traditional预测Image (用于分析)
    print(f"\n3. 使用Text+Traditional预测Image (分析用)...")
    scaler_text = StandardScaler()
    text_scaled = scaler_text.fit_transform(text_reduced)
    text_trad_combined = np.hstack([text_scaled, trad_scaled])
    
    image_pred_by_text_trad = np.zeros_like(image_reduced)
    for i in range(image_reduced.shape[1]):
        if (i + 1) % 10 == 0:
            print(f"  处理 Image feature {i+1}/{image_reduced.shape[1]}")
        
        model = ModelClass(alpha=alpha)
        
        X = text_trad_combined
        y = image_reduced[:, i]
        
        valid_mask = ~(np.isnan(y) | np.isnan(X).any(axis=1))
        X_valid = X[valid_mask]
        y_valid = y[valid_mask]
        
        try:
            model.fit(X_valid, y_valid)
            image_pred_by_text_trad[:, i] = model.predict(X)
        except:
            image_pred_by_text_trad[:, i] = 0
    
    # 4. 使用Image+Traditional预测Text (用于分析)
    print(f"\n4. 使用Image+Traditional预测Text (分析用)...")
    scaler_image = StandardScaler()
    image_scaled = scaler_image.fit_transform(image_reduced)
    image_trad_combined = np.hstack([image_scaled, trad_scaled])
    
    text_pred_by_image_trad = np.zeros_like(text_reduced)
    for i in range(text_reduced.shape[1]):
        if (i + 1) % 10 == 0:
            print(f"  处理 Text feature {i+1}/{text_reduced.shape[1]}")
        
        model = ModelClass(alpha=alpha)
        
        X = image_trad_combined
        y = text_reduced[:, i]
        
        valid_mask = ~(np.isnan(y) | np.isnan(X).any(axis=1))
        X_valid = X[valid_mask]
        y_valid = y[valid_mask]
        
        try:
            model.fit(X_valid, y_valid)
            text_pred_by_image_trad[:, i] = model.predict(X)
        except:
            text_pred_by_image_trad[:, i] = 0
    
    print("\n正交化完成!")
    print(f"Image orthogonal shape: {image_orthogonal.shape}")
    print(f"Text orthogonal shape: {text_orthogonal.shape}")
    
    # 检查结果
    print(f"\nImage正交化统计:")
    print(f"  原始标准差: {np.std(image_reduced, axis=0).mean():.4f}")
    print(f"  正交后标准差: {np.std(image_orthogonal, axis=0).mean():.4f}")
    print(f"  被预测部分标准差: {np.std(image_pred_by_trad, axis=0).mean():.4f}")
    
    print(f"\nText正交化统计:")
    print(f"  原始标准差: {np.std(text_reduced, axis=0).mean():.4f}")
    print(f"  正交后标准差: {np.std(text_orthogonal, axis=0).mean():.4f}")
    print(f"  被预测部分标准差: {np.std(text_pred_by_trad, axis=0).mean():.4f}")
    
    return {
        'image_ortho': image_orthogonal,
        'text_ortho': text_orthogonal,
        'image_predicted_by_trad': image_pred_by_trad,
        'text_predicted_by_trad': text_pred_by_trad,
        'image_predicted_by_text_trad': image_pred_by_text_trad,
        'text_predicted_by_image_trad': text_pred_by_image_trad,
    }
    
# ============================================================================
# 第四部分：主预测模型
# ============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
import xgboost as xgb
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import warnings
warnings.filterwarnings('ignore')


class LSTMModel(nn.Module):
    """LSTM model for sequential prediction"""
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        output = self.fc(lstm_out[:, -1, :])
        return output.squeeze()


class StockReturnPredictor:
    """
    Enhanced Stock Return Predictor with multiple models and training visualization
    
    Supported models:
    - linear: Linear Regression
    - ridge: Ridge Regression
    - lasso: Lasso Regression
    - elastic_net: Elastic Net (NEW)
    - random_forest: Random Forest Regressor
    - xgboost: XGBoost with early stopping (NEW)
    - lightgbm: LightGBM with early stopping (NEW)
    - mlp: Multi-Layer Perceptron with dropout (NEW)
    - lstm: LSTM with early stopping
    """
    
    def __init__(self, model_type='ridge', alpha=1.0, lstm_params=None, **kwargs):
        """
        Parameters:
        -----------
        model_type : str
            Model type selection
        alpha : float
            Regularization parameter
        lstm_params : dict
            LSTM-specific parameters
        **kwargs : additional model-specific parameters
        """
        self.model_type = model_type
        self.alpha = alpha
        self.training_history = {'train_loss': [], 'val_loss': []}
        
        # Initialize model based on type
        if model_type == 'linear':
            self.model = LinearRegression()
        elif model_type == 'ridge':
            self.model = Ridge(alpha=alpha, solver='svd')
        elif model_type == 'lasso':
            self.model = Lasso(alpha=alpha, max_iter=5000)
        elif model_type == 'elastic_net':
            # Elastic Net with L1 and L2 regularization
            self.model = ElasticNet(
                alpha=alpha, 
                l1_ratio=kwargs.get('l1_ratio', 0.5),  # Balance between L1 and L2
                max_iter=10000,
                random_state=42
            )
        elif model_type == 'random_forest':
            self.model = RandomForestRegressor(
                n_estimators=100, 
                max_depth=10, 
                random_state=42, 
                n_jobs=-1
            )
        elif model_type == 'xgboost':
            # XGBoost with early stopping
            self.model = xgb.XGBRegressor(
                n_estimators=1000,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,  # L1 regularization
                reg_lambda=1.0,  # L2 regularization
                random_state=42,
                early_stopping_rounds=50,
                eval_metric='rmse'
            )
        elif model_type == 'lightgbm':
            # LightGBM with early stopping
            self.model = lgb.LGBMRegressor(
                n_estimators=1000,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                force_row_wise=True,
                verbose=-1
            )
        elif model_type == 'mlp':
            # MLP with dropout and early stopping
            self.model = MLPRegressor(
                hidden_layer_sizes=(128, 64, 32),
                activation='relu',
                alpha=0.01,  # L2 regularization
                batch_size=64,
                learning_rate_init=0.001,
                max_iter=1000,
                early_stopping=True,
                validation_fraction=0.2,
                n_iter_no_change=20,
                random_state=42,
                verbose=False
            )
        elif model_type == 'lstm':
            # LSTM parameters
            if lstm_params is None:
                lstm_params = {}
            self.hidden_size = lstm_params.get('hidden_size', 64)
            self.num_layers = lstm_params.get('num_layers', 2)
            self.dropout = lstm_params.get('dropout', 0.3)  # Increased dropout
            self.epochs = lstm_params.get('epochs', 100)
            self.batch_size = lstm_params.get('batch_size', 32)
            self.learning_rate = lstm_params.get('learning_rate', 0.001)
            self.sequence_length = lstm_params.get('sequence_length', 10)
            self.patience = lstm_params.get('patience', 15)  # Early stopping
            
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model = None
            self.scaler_X = None
            self.scaler_y = None
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")
        
        self.feature_importance_ = None
        self.feature_names_ = None
    
    def prepare_features(self, image_ortho, text_ortho, trad_factors):
        """Concatenate all features"""
        return np.hstack([image_ortho, text_ortho, trad_factors])
    
    def fit(self, X_train, y_train, feature_names=None, X_val=None, y_val=None):
        """
        Train the model
        
        Parameters:
        -----------
        X_train : array-like
            Training features
        y_train : array-like
            Training targets
        feature_names : list, optional
            Feature names for importance plotting
        X_val : array-like, optional
            Validation features (for models with early stopping)
        y_val : array-like, optional
            Validation targets (for models with early stopping)
        """
        self.feature_names_ = feature_names
        
        # Create validation split if not provided
        if X_val is None and self.model_type in ['xgboost', 'lightgbm', 'lstm']:
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42
            )
        
        # Train based on model type
        if self.model_type == 'lstm':
            return self._fit_lstm(X_train, y_train, X_val, y_val)
        elif self.model_type == 'xgboost':
            return self._fit_xgboost(X_train, y_train, X_val, y_val)
        elif self.model_type == 'lightgbm':
            return self._fit_lightgbm(X_train, y_train, X_val, y_val)
        elif self.model_type == 'mlp':
            return self._fit_mlp(X_train, y_train)
        else:
            # Standard sklearn fit
            self.model.fit(X_train, y_train)
            
            # Extract feature importance
            if self.model_type in ['linear', 'ridge', 'lasso', 'elastic_net']:
                self.feature_importance_ = np.abs(self.model.coef_)
            elif self.model_type == 'random_forest':
                self.feature_importance_ = self.model.feature_importances_
            
            train_score = self.model.score(X_train, y_train)
            print(f"\n训练集 R²: {train_score:.4f}")
            
            return self
    
    def _fit_xgboost(self, X_train, y_train, X_val, y_val):
        """Train XGBoost with early stopping and record training history"""
        eval_set = [(X_train, y_train), (X_val, y_val)]
        
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False
        )
        
        # Extract training history
        results = self.model.evals_result()
        self.training_history['train_loss'] = results['validation_0']['rmse']
        self.training_history['val_loss'] = results['validation_1']['rmse']
        
        # Feature importance
        self.feature_importance_ = self.model.feature_importances_
        
        train_score = self.model.score(X_train, y_train)
        print(f"\n训练集 R²: {train_score:.4f}")
        print(f"最佳迭代: {self.model.best_iteration}")
        
        return self
    
    def _fit_lightgbm(self, X_train, y_train, X_val, y_val):
        """Train LightGBM with early stopping and record training history"""
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            eval_metric='rmse',
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=0)
            ]
        )
        
        # Extract training history
        self.training_history['train_loss'] = self.model.evals_result_['training']['rmse']
        self.training_history['val_loss'] = self.model.evals_result_['valid_1']['rmse']
        
        # Feature importance
        self.feature_importance_ = self.model.feature_importances_
        
        train_score = self.model.score(X_train, y_train)
        print(f"\n训练集 R²: {train_score:.4f}")
        print(f"最佳迭代: {self.model.best_iteration_}")
        
        return self
    
    def _fit_mlp(self, X_train, y_train):
        """Train MLP and record training history"""
        self.model.fit(X_train, y_train)
        
        # MLP records loss curve during training
        self.training_history['train_loss'] = self.model.loss_curve_
        # MLP doesn't separate validation loss in loss_curve_, but uses validation_scores_
        if hasattr(self.model, 'validation_scores_'):
            # Convert R² to approximate RMSE-like metric for consistency
            self.training_history['val_loss'] = [
                np.sqrt(1 - score) if score <= 1 else 0 
                for score in self.model.validation_scores_
            ]
        
        train_score = self.model.score(X_train, y_train)
        print(f"\n训练集 R²: {train_score:.4f}")
        print(f"训练迭代: {self.model.n_iter_}")
        
        return self
    
    def _fit_lstm(self, X_train, y_train, X_val, y_val):
        """Train LSTM with early stopping and record training history"""
        from sklearn.preprocessing import StandardScaler
        
        # Standardization
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        
        X_train_scaled = self.scaler_X.fit_transform(X_train)
        y_train_scaled = self.scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
        
        X_val_scaled = self.scaler_X.transform(X_val)
        y_val_scaled = self.scaler_y.transform(y_val.reshape(-1, 1)).flatten()
        
        # Create sequences
        X_train_seq, y_train_seq = self._create_sequences(X_train_scaled, y_train_scaled)
        X_val_seq, y_val_seq = self._create_sequences(X_val_scaled, y_val_scaled)
        
        # Initialize model
        input_size = X_train_seq.shape[2]
        self.model = LSTMModel(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout
        ).to(self.device)
        
        # Prepare data loaders
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train_seq),
            torch.FloatTensor(y_train_seq)
        )
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        
        val_dataset = TensorDataset(
            torch.FloatTensor(X_val_seq),
            torch.FloatTensor(y_val_seq)
        )
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        
        # Training setup
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-5)
        
        # Early stopping
        best_val_loss = float('inf')
        patience_counter = 0
        
        # Training loop
        for epoch in range(self.epochs):
            # Training phase
            self.model.train()
            train_loss = 0
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # Validation phase
            self.model.eval()
            val_loss = 0
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                    outputs = self.model(X_batch)
                    loss = criterion(outputs, y_batch)
                    val_loss += loss.item()
            
            val_loss /= len(val_loader)
            
            # Record history
            self.training_history['train_loss'].append(np.sqrt(train_loss))
            self.training_history['val_loss'].append(np.sqrt(val_loss))
            
            # Print progress
            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{self.epochs}], '
                      f'Train Loss: {np.sqrt(train_loss):.6f}, '
                      f'Val Loss: {np.sqrt(val_loss):.6f}')
            
            # Early stopping check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                self.best_model_state = self.model.state_dict()
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print(f'Early stopping at epoch {epoch+1}')
                    # Restore best model
                    self.model.load_state_dict(self.best_model_state)
                    break
        
        # Calculate training R²
        self.model.eval()
        with torch.no_grad():
            X_train_tensor = torch.FloatTensor(X_train_seq).to(self.device)
            y_pred = self.model(X_train_tensor).cpu().numpy()
            y_true = y_train_seq
            r2 = r2_score(y_true, y_pred)
            print(f"\n训练集 R²: {r2:.4f}")
        
        return self
    
    def _create_sequences(self, X, y):
        """Create LSTM sequences"""
        X_seq, y_seq = [], []
        for i in range(len(X) - self.sequence_length):
            X_seq.append(X[i:i+self.sequence_length])
            y_seq.append(y[i+self.sequence_length])
        return np.array(X_seq), np.array(y_seq)
    
    def predict(self, X_test):
        """Make predictions"""
        if self.model_type == 'lstm':
            return self._predict_lstm(X_test)
        else:
            return self.model.predict(X_test)
    
    def _predict_lstm(self, X_test):
        """LSTM prediction"""
        X_scaled = self.scaler_X.transform(X_test)
        
        X_seq = []
        for i in range(len(X_scaled) - self.sequence_length):
            X_seq.append(X_scaled[i:i+self.sequence_length])
        X_seq = np.array(X_seq)
        
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_seq).to(self.device)
            y_pred_scaled = self.model(X_tensor).cpu().numpy()
        
        y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        
        full_pred = np.full(len(X_test), np.nan)
        full_pred[self.sequence_length:] = y_pred
        
        return full_pred
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred = self.predict(X_test)
        
        # Remove NaN values for LSTM
        if self.model_type == 'lstm':
            valid_mask = ~np.isnan(y_pred)
            y_pred = y_pred[valid_mask]
            y_test = y_test[valid_mask]
        
        # Calculate metrics
        if self.model_type == 'lstm':
            r2 = r2_score(y_test, y_pred)
        else:
            r2 = self.model.score(X_test, y_test)
        
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        
        # Direction accuracy
        direction_accuracy = np.mean((y_test > 0) == (y_pred > 0))
        
        print(f"\n{'='*60}")
        print(f"模型评估结果 ({self.model_type})")
        print(f"{'='*60}")
        print(f"测试集 R²: {r2:.4f}")
        print(f"RMSE: {rmse:.6f}")
        print(f"MAE: {mae:.6f}")
        print(f"方向准确率: {direction_accuracy:.2%}")
        
        return {
            'r2': r2,
            'rmse': rmse,
            'mae': mae,
            'direction_accuracy': direction_accuracy,
            'predictions': y_pred
        }
    
    def plot_feature_importance(self, top_n=30):
        """Plot feature importance"""
        if self.feature_importance_ is None:
            print("特征重要性未计算")
            return
        
        indices = np.argsort(self.feature_importance_)[-top_n:]
        
        plt.figure(figsize=(10, 8))
        plt.barh(range(top_n), self.feature_importance_[indices])
        
        if self.feature_names_ is not None:
            labels = [self.feature_names_[i] for i in indices]
            plt.yticks(range(top_n), labels)
        else:
            plt.yticks(range(top_n), indices)
        
        plt.xlabel('Feature Importance')
        plt.title(f'Top {top_n} Most Important Features ({self.model_type})')
        plt.tight_layout()
        plt.savefig(f'./pic/feature_importance_{self.model_type}.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        print(f"特征重要性图已保存")
    
    def plot_training_history(self):
        """Plot training and validation loss curves"""
        if not self.training_history['train_loss']:
            print("没有训练历史记录")
            return
        
        plt.figure(figsize=(10, 6))
        plt.plot(self.training_history['train_loss'], label='Training Loss', linewidth=2)
        
        if self.training_history['val_loss']:
            plt.plot(self.training_history['val_loss'], label='Validation Loss', linewidth=2)
        
        plt.xlabel('Epoch / Iteration', fontsize=12)
        plt.ylabel('RMSE Loss', fontsize=12)
        plt.title(f'Training History - {self.model_type.upper()}', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(f'./pic/training_history_{self.model_type}.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        print(f"训练历史曲线已保存: ./pic/training_history_{self.model_type}.png")


def compare_models_training(predictors_dict):
    """
    Compare training histories of multiple models
    
    Parameters:
    -----------
    predictors_dict : dict
        Dictionary of {model_name: predictor_object}
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Training Loss
    for name, predictor in predictors_dict.items():
        if predictor.training_history['train_loss']:
            ax1.plot(predictor.training_history['train_loss'], 
                    label=name, linewidth=2, alpha=0.8)
    
    ax1.set_xlabel('Epoch / Iteration', fontsize=12)
    ax1.set_ylabel('Training RMSE Loss', fontsize=12)
    ax1.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Validation Loss
    for name, predictor in predictors_dict.items():
        if predictor.training_history['val_loss']:
            ax2.plot(predictor.training_history['val_loss'], 
                    label=name, linewidth=2, alpha=0.8)
    
    ax2.set_xlabel('Epoch / Iteration', fontsize=12)
    ax2.set_ylabel('Validation RMSE Loss', fontsize=12)
    ax2.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('./pic/model_comparison_training.png', 
               dpi=300, bbox_inches='tight')
    plt.close()
    
    print("模型对比图已保存: ./pic/model_comparison_training.png")