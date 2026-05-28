import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV

from feature_origin import extract_features,feature_names  

ROOT=Path(__file__).parent  #项目根目录
DATA_DIR=ROOT/'data'  #数据目录
MODEL_DIR=ROOT/'model'  #模型目录
MODEL_DIR.mkdir(exist_ok=True)  #如果模型目录不存在则创建

# 加载数据集
def load_dataset(split="train"):
    split_dir = DATA_DIR/split             #数据集目录
    class_dirs = sorted([d.name for d in split_dir.iterdir() if d.is_dir()])  #类别列表
    
    X, y = [], []
    class_names=[]
    for label,class_dir in enumerate(class_dirs):
        class_names.append(class_dir.name)
        pngs=list(class_dir.glob("*.png"))
        print(f"[{split}]{class_dir.name}: {len(pngs)} samples")

        for png in pngs:
            try: 
                gray=np.array(Image.open(png).convert("L"))  #读取图像并转换为灰度图
            except Exception:
                continue
            feats=extract_features(gray)  #提取特征
            X.append(feats)  #添加特征到数据集
            y.append(label)  #添加标签到数据集

    x=np.array(X,dtype=np.float32)
    y=np.array(y,dtype=np.int32)
    return x,y,class_names
        
def train_with_gridsearch(X_train, y_train):
    param_grid={
        "C":[0.1,1,10,100],
        "gamma":["scale","auto",0.01,0.1],
        "kernel":["rbf","linear"],
    }

    base=SVC(probability=True,random_state=42,cache_size=500)
    gs=GridSearchCV(base, param_grid,cv=5,n_jobs=-1,verbose=1)  
    gs.fit(X_train, y_train)
    print(f"最佳参数:{gs.best_params_}")  #打印出交叉验证中平均表现最好的超参数组合
    print(f"最佳交叉验证分数:{gs.best_score_:.4f}")  #打印出交叉验证中平均表现最好的模型的分数
    return gs.best_estimator_      #返回交叉验证中平均表现最好的模型

def train_single(X_train,y_train):  #使用单一超参数训练模型
    clf=SVC(C=1, gamma=0.01,kernel="rbf",probability=True,random_state=42, cache_size=500)
    clf.fit(X_train,y_train)
    return clf

def main():
    quick="--quick" in sys.argv  #如果命令行参数中包含"--quick"，则启用快速模式
    print("加载训练数据...")
    X_train,y_train,class_names=load_dataset("train")
    print(f"训练数据:{X_train.shape},类别{len(class_names)}")

    print("\n"+"="*50)
    if quick:
        print("快速模式（跳过网格搜索）")
        clf=train_single(X_train,y_train)
    else:
        print("网格搜索调参...")
        clf=train_with_gridsearch(X_train,y_train)

    scaler=StandardScaler()   #标准化特征
    X_train_scaled=scaler.fit_transform(X_train)
    clf.fit(X_train_scaled,y_train)  #使用训练数据训练模型

    y_pred=clf.predict(X_train_scaled)
    trai_acc=np.mean(y_pred==y_train)  #计算训练准确率
    print(f"训练准确率:{trai_acc:.4f}")

    print("\n加载测试集...")
    X_test,y_test,_=load_dataset("test")
    X_test_scaled=scaler.transform(X_test)
    y_test_pred=clf.predict(X_test_scaled)
    test_acc=np.mean(y_test_pred==y_test)  #计算测试准确率
    print(f"测试准确率:{test_acc:.4f}")

    print("\n分类报告:")
    print(classification_report(y_test,y_test_pred,target_names=class_names))  #打印分类报告

    cm=confusion_matrix(y_test,y_test_pred)  #计算混淆矩阵
    print("混淆矩阵:")
    print(cm)

    model_path=MODEL_DIR/"svm_model.pkl"
    with open(model_path,"wb") as f:
        pickle.dump([
            "classifier",clf,
            "scaler",scaler,
            "class_names",class_names
        ],f)
    print(f"模型已保存到:{model_path}")

    np.save(MODEL_DIR/"confusion_matrix.npy",cm)  #保存混淆矩阵到文件
    np.save(MODEL_DIR/"feature_names.npy",
            np.abs(clf.coef_).mean(axis=0) if clf.kernel=="linear" else np.zeros(1))  
    
if __name__=="__main__":
    main()
