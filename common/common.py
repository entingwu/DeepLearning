import os
import torch
import torch.nn as nn
import pandas as pd

from sklearn.model_selection import train_test_split # 划分数据集
from sklearn.compose import ColumnTransformer # 列转换器
from sklearn.preprocessing import MinMaxScaler, StandardScaler, OneHotEncoder # 针对数值型和类别型特征的处理操作
from sklearn.pipeline import Pipeline # 管道操作
from sklearn.impute import SimpleImputer # 处理缺失值

_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def get_digital_data():
    data = pd.read_csv(os.path.join(_DATA_DIR, "train.csv"))

    x = data.drop("label", axis=1)
    y = data["label"]

    # 划分数据集
    train_x,test_x,train_y,test_y = train_test_split(x,y,test_size=0.2,random_state=42)

    # 归一化处理[0,1]
    scaler = MinMaxScaler()
    train_x = scaler.fit_transform(train_x)
    test_x = scaler.transform(test_x)

    train_x = torch.tensor(train_x).float()
    test_x = torch.tensor(test_x).float()

    train_y = torch.tensor(train_y.values)
    test_y = torch.tensor(test_y.values)

    return train_x,train_y,test_x,test_y

def get_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else: 
        return "cpu"
    
def get_house_data():
    # 1. 从文件读取数据
    df = pd.read_csv(os.path.join(_DATA_DIR, "house_prices.csv"))

    # 2. 去掉无关特征 (特征选择)
    df.drop('Id', axis=1, inplace=True) # 删掉名为 'Id' 的那一列

    # 3. 划分特征和目标值
    X = df.drop('SalePrice', axis=1) # 删掉 'SalePrice' 那一列,剩下的作为特征 
    y = df["SalePrice"]

    # 4. 划分训练集和测试集
    train_x, test_x, train_y, test_y = train_test_split(X, y, test_size=0.2, random_state=42) # 0.2 = 20% test, 80% train

    # 5. 特征预处理 (特征转换)
    # 5.1 筛选两类特征： 数值型 和 类别型
    numerical_features = X.select_dtypes(exclude=['object']).columns
    categorical_features = X.select_dtypes(include=['object']).columns
    
    # 5.2 对两种类型的特征，分布定义不同的转换操作
    numerical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy='mean')), # 用均值填充缺失值
        ("scaler", StandardScaler()), # 标准化
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="NaN")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    # 5.3 构建列转换器
    # ('num', 'numerical_transformer', 'numerical_features')
    preprocessor = ColumnTransformer([
        ('num', numerical_transformer, numerical_features),
        ('category', categorical_transformer, categorical_features)
    ])
    
    # 5.4 做列转换，并生成新的DataFrame
    # train_x = pd.DataFrame(preprocessor.fit_transform(train_x).toarray(), columns=preprocessor.get_feature_names_out())
    train_x = preprocessor.fit_transform(train_x) # ndarray
    test_x = preprocessor.transform(test_x)
    # y是标签，不用转换

    # 5.5 构建Tensor数据集
    # train_x 是 ndarray, train_y 是 pandas, 要取values
    train_x = torch.tensor(train_x).float()
    test_x = torch.tensor(test_x).float()
    
    # train_y 是回归问题(房价),不走特征管道,直接转成 float
    train_y = torch.tensor(train_y.values).float()
    test_y = torch.tensor(test_y.values).float()
    return train_x, train_y, test_x, test_y


def get_fashion_data():
    train_data = pd.read_csv(os.path.join(_DATA_DIR, "fashion-mnist_train.csv"))
    test_data = pd.read_csv(os.path.join(_DATA_DIR, "fashion-mnist_test.csv"))

    # 行全要，列去掉label
    train_x = train_data.iloc[:, 1:].values
    test_x = test_data.iloc[:, 1:].values

    train_y = train_data.iloc[:, 0].values
    test_y = test_data.iloc[:, 0].values

    # 转换为Tensor, (N,C,H,W)
    train_x = torch.tensor(train_x).reshape(-1, 1, 28, 28).float()
    test_x = torch.tensor(test_x).reshape(-1, 1, 28, 28).float()

    train_y = torch.tensor(train_y)
    test_y = torch.tensor(test_y)

    return train_x, train_y, test_x, test_y

if __name__ == '__main__':
    train_x, train_y, test_x, test_y = get_house_data()
    print(train_x.shape, test_y.shape, test_x.shape[1], test_y.shape)