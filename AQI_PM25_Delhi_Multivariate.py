import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 5)
pd.set_option('display.max_columns', 50)


# ## 1. Load dữ liệu
# 
# Dữ liệu đã được lọc sẵn cho thành phố **Delhi** từ bộ dữ liệu gốc (`city_day.csv` và `city_hour.csv`) để nhẹ hơn và dễ chạy.


day_df = pd.read_csv('delhi_day.csv', parse_dates=['Date'])
hour_df = pd.read_csv('delhi_hour.csv', parse_dates=['Datetime'])

day_df = day_df.sort_values('Date').reset_index(drop=True)
hour_df = hour_df.sort_values('Datetime').reset_index(drop=True)

print('Dữ liệu theo NGÀY:', day_df.shape)
print('Khoảng thời gian:', day_df['Date'].min(), '->', day_df['Date'].max())
print()
print('Dữ liệu theo GIỜ:', hour_df.shape)
print('Khoảng thời gian:', hour_df['Datetime'].min(), '->', hour_df['Datetime'].max())

day_df.head()


hour_df.head()


# ## 2. Phân tích khám phá dữ liệu (EDA)
# 
# ### 2.1 Tỷ lệ dữ liệu thiếu


missing_day = day_df.isna().mean().sort_values(ascending=False) * 100
missing_hour = hour_df.isna().mean().sort_values(ascending=False) * 100

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
missing_day[missing_day > 0].plot(kind='bar', ax=axes[0], color='steelblue')
axes[0].set_title('Tỷ lệ thiếu (%) - Dữ liệu theo ngày')
axes[0].set_ylabel('% missing')

missing_hour[missing_hour > 0].plot(kind='bar', ax=axes[1], color='indianred')
axes[1].set_title('Tỷ lệ thiếu (%) - Dữ liệu theo giờ')
axes[1].set_ylabel('% missing')
plt.tight_layout()
plt.show()


# ### 2.2 Xu hướng AQI và PM2.5 theo thời gian


fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
axes[0].plot(day_df['Date'], day_df['PM2.5'], color='darkorange', linewidth=0.8)
axes[0].set_title('Nồng độ PM2.5 theo ngày - Delhi (2015-2020)')
axes[0].set_ylabel('PM2.5 (µg/m³)')

axes[1].plot(day_df['Date'], day_df['AQI'], color='crimson', linewidth=0.8)
axes[1].set_title('Chỉ số AQI theo ngày - Delhi (2015-2020)')
axes[1].set_ylabel('AQI')
axes[1].set_xlabel('Thời gian')
plt.tight_layout()
plt.show()


# Có thể thấy rõ **tính mùa vụ**: PM2.5/AQI tăng mạnh vào mùa đông (tháng 11-1) do nghịch nhiệt và đốt rơm rạ, giảm vào mùa mưa (tháng 7-9).

# ### 2.3 Ma trận tương quan giữa các biến ô nhiễm


pollutants = ['PM2.5','PM10','NO','NO2','NOx','NH3','CO','SO2','O3','Benzene','Toluene','Xylene','AQI']
corr = day_df[pollutants].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, square=True)
plt.title('Ma trận tương quan giữa các chất ô nhiễm (dữ liệu ngày)')
plt.tight_layout()
plt.show()


# **Nhận xét:** PM10 tương quan rất mạnh với PM2.5 (hai loại bụi mịn), và AQI tương quan mạnh với PM2.5/PM10 — điều này khẳng định hướng tiếp cận đa biến (multivariate) là hợp lý: các chất ô nhiễm khác chứa nhiều thông tin hữu ích để dự báo PM2.5 và AQI.



day_df['Month'] = day_df['Date'].dt.month
monthly_pm25 = day_df.groupby('Month')['PM2.5'].mean()

plt.figure(figsize=(10, 5))
monthly_pm25.plot(kind='bar', color='teal')
plt.title('PM2.5 trung bình theo tháng - Delhi')
plt.xlabel('Tháng')
plt.ylabel('PM2.5 trung bình (µg/m³)')
plt.xticks(rotation=0)
plt.show()


# ## 3. Xử lý dữ liệu thiếu (Missing Values)

def clean_missing(df, time_col):
    df = df.copy()
    df = df.drop(columns=['Xylene'], errors='ignore')
    df = df.set_index(time_col)
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].interpolate(method='linear', limit_direction='both')
    df = df.reset_index()
    return df

day_clean = clean_missing(day_df.drop(columns=['Month'], errors='ignore'), 'Date')
hour_clean = clean_missing(hour_df, 'Datetime')

print('Missing sau khi xử lý (ngày):')
print(day_clean.isna().sum().sum(), 'giá trị thiếu còn lại')
print('Missing sau khi xử lý (giờ):')
print(hour_clean.isna().sum().sum(), 'giá trị thiếu còn lại')

# Loại các dòng vẫn còn thiếu AQI_Bucket (không dùng trong hồi quy) hoặc target
day_clean = day_clean.dropna(subset=['PM2.5', 'AQI']).reset_index(drop=True)
hour_clean = hour_clean.dropna(subset=['PM2.5', 'AQI']).reset_index(drop=True)
print(day_clean.shape, hour_clean.shape)


# ## 4. Feature Engineering


def add_time_features(df, time_col):
    df = df.copy()
    df['month'] = df[time_col].dt.month
    df['dayofweek'] = df[time_col].dt.dayofweek
    df['season'] = df['month'] % 12 // 3 + 1  # 1:winter-ish grouping
    return df

def add_lag_features(df, cols, lags, time_col):
    df = df.copy()
    for col in cols:
        for lag in lags:
            df[f'{col}_lag{lag}'] = df[col].shift(lag)
    return df

def add_rolling_features(df, cols, windows):
    df = df.copy()
    for col in cols:
        for w in windows:
            df[f'{col}_roll{w}'] = df[col].shift(1).rolling(window=w).mean()
    return df

# ---- Dữ liệu ngày: lag 1, 3, 7 ngày; rolling 3, 7 ngày ----
day_feat = add_time_features(day_clean, 'Date')
day_feat = add_lag_features(day_feat, ['PM2.5', 'AQI'], [1, 3, 7], 'Date')
day_feat = add_rolling_features(day_feat, ['PM2.5', 'AQI'], [3, 7])
day_feat = day_feat.dropna().reset_index(drop=True)

# ---- Dữ liệu giờ: lag 1, 3, 24 giờ; rolling 6, 24 giờ ----
hour_feat = add_time_features(hour_clean, 'Datetime')
hour_feat = add_lag_features(hour_feat, ['PM2.5', 'AQI'], [1, 3, 24], 'Datetime')
hour_feat = add_rolling_features(hour_feat, ['PM2.5', 'AQI'], [6, 24])
hour_feat = hour_feat.dropna().reset_index(drop=True)

print('Dữ liệu ngày sau feature engineering:', day_feat.shape)
print('Dữ liệu giờ sau feature engineering:', hour_feat.shape)
day_feat.head()


# ## 5. Chia train/test theo thời gian
# 
# Vì đây là dữ liệu chuỗi thời gian, ta **không** chia ngẫu nhiên (random split) để tránh rò rỉ
# thông tin từ tương lai vào quá khứ. Thay vào đó, 80% dữ liệu đầu (theo thời gian) dùng để train,
# 20% cuối cùng dùng để test.


def time_split(df, test_ratio=0.2):
    n = len(df)
    split_idx = int(n * (1 - test_ratio))
    return df.iloc[:split_idx], df.iloc[split_idx:]

day_train, day_test = time_split(day_feat)
hour_train, hour_test = time_split(hour_feat)

print(f'Ngày  -> train: {day_train.shape}, test: {day_test.shape}')
print(f'Giờ   -> train: {hour_train.shape}, test: {hour_test.shape}')


# ## 6. Xây dựng & so sánh các mô hình hồi quy
# 
# Các đặc trưng đầu vào (X): các chất ô nhiễm khác + đặc trưng thời gian + đặc trưng lag/rolling.
# Biến mục tiêu (y): dự báo **PM2.5** và **AQI** — chạy riêng cho từng target.
# 
# Mô hình so sánh: **Linear Regression**, **Ridge**, **Random Forest**, **Gradient Boosting**, **XGBoost**.


def get_feature_cols(df, target):
    exclude = ['Date', 'Datetime', 'City', 'AQI_Bucket', 'PM2.5', 'AQI']
    return [c for c in df.columns if c not in exclude]

def evaluate_models(train, test, target, feature_cols):
    X_train, y_train = train[feature_cols], train[target]
    X_test, y_test = test[feature_cols], test[target]

    models = {
        'Linear Regression': LinearRegression(),
        'Ridge': Ridge(alpha=1.0),
        'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42),
        'XGBoost': XGBRegressor(n_estimators=200, max_depth=5, learning_rate=0.08, random_state=42,
                                 n_jobs=-1, tree_method='hist'),
    }

    results = []
    preds = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        preds[name] = y_pred
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        results.append({'Model': name, 'RMSE': rmse, 'MAE': mae, 'R2': r2})

    results_df = pd.DataFrame(results).sort_values('RMSE').reset_index(drop=True)
    return results_df, preds, models, y_test


# ### 6.1 Dữ liệu theo NGÀY — Dự báo PM2.5


day_feature_cols = get_feature_cols(day_feat, 'PM2.5')
day_pm25_results, day_pm25_preds, day_pm25_models, day_pm25_ytest = evaluate_models(
    day_train, day_test, 'PM2.5', day_feature_cols)
day_pm25_results


# ### 6.2 Dữ liệu theo NGÀY — Dự báo AQI


day_feature_cols_aqi = get_feature_cols(day_feat, 'AQI')
day_aqi_results, day_aqi_preds, day_aqi_models, day_aqi_ytest = evaluate_models(
    day_train, day_test, 'AQI', day_feature_cols_aqi)
day_aqi_results


# ### 6.3 Dữ liệu theo GIỜ — Dự báo PM2.5


hour_feature_cols = get_feature_cols(hour_feat, 'PM2.5')
hour_pm25_results, hour_pm25_preds, hour_pm25_models, hour_pm25_ytest = evaluate_models(
    hour_train, hour_test, 'PM2.5', hour_feature_cols)
hour_pm25_results


# ### 6.4 Dữ liệu theo GIỜ — Dự báo AQI


hour_feature_cols_aqi = get_feature_cols(hour_feat, 'AQI')
hour_aqi_results, hour_aqi_preds, hour_aqi_models, hour_aqi_ytest = evaluate_models(
    hour_train, hour_test, 'AQI', hour_feature_cols_aqi)
hour_aqi_results


# ## 7. Trực quan hóa kết quả


best_day_pm25 = day_pm25_results.iloc[0]['Model']
best_day_aqi = day_aqi_results.iloc[0]['Model']

fig, axes = plt.subplots(2, 1, figsize=(14, 8))
axes[0].plot(day_test['Date'].values, day_pm25_ytest.values, label='Thực tế', color='black', linewidth=1)
axes[0].plot(day_test['Date'].values, day_pm25_preds[best_day_pm25], label=f'Dự báo ({best_day_pm25})', color='orangered', linewidth=1)
axes[0].set_title(f'PM2.5 thực tế vs dự báo - Delhi (ngày) - Mô hình tốt nhất: {best_day_pm25}')
axes[0].legend()

axes[1].plot(day_test['Date'].values, day_aqi_ytest.values, label='Thực tế', color='black', linewidth=1)
axes[1].plot(day_test['Date'].values, day_aqi_preds[best_day_aqi], label=f'Dự báo ({best_day_aqi})', color='steelblue', linewidth=1)
axes[1].set_title(f'AQI thực tế vs dự báo - Delhi (ngày) - Mô hình tốt nhất: {best_day_aqi}')
axes[1].legend()
plt.tight_layout()
plt.show()


fig, axes = plt.subplots(1, 2, figsize=(16, 5))
axes[0].bar(day_pm25_results['Model'], day_pm25_results['RMSE'], color='coral')
axes[0].set_title('So sánh RMSE các mô hình - Dự báo PM2.5 (ngày)')
axes[0].tick_params(axis='x', rotation=30)

axes[1].bar(day_aqi_results['Model'], day_aqi_results['RMSE'], color='cornflowerblue')
axes[1].set_title('So sánh RMSE các mô hình - Dự báo AQI (ngày)')
axes[1].tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.show()


# ### 7.1 Mức độ quan trọng của các đặc trưng (Feature Importance)
# 
# Dùng mô hình Random Forest / XGBoost để xem biến nào ảnh hưởng nhiều nhất đến PM2.5.


rf_model = day_pm25_models['Random Forest']
importances = pd.Series(rf_model.feature_importances_, index=day_feature_cols).sort_values(ascending=False).head(15)

plt.figure(figsize=(10, 6))
importances.plot(kind='barh', color='seagreen')
plt.gca().invert_yaxis()
plt.title('Top 15 đặc trưng quan trọng nhất - Dự báo PM2.5 (Random Forest, dữ liệu ngày)')
plt.xlabel('Mức độ quan trọng')
plt.tight_layout()
plt.show()
