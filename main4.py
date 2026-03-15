import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# 读取数据
shuju = pd.read_csv('train.csv')
ceshi_shuju = pd.read_csv('202211021_test.csv')
xunlian_tezheng = shuju.iloc[:, :16]
biaoqian = shuju.iloc[:, -1]
ceshi_tezheng = ceshi_shuju.iloc[:, :16]

# 编码
biaoqian_bianmaqi = {}
for lie in xunlian_tezheng.columns:
    if xunlian_tezheng[lie].dtype == 'object':
        biaoqian_bianmaqi[lie] = LabelEncoder()
        xunlian_tezheng[lie] = biaoqian_bianmaqi[lie].fit_transform(xunlian_tezheng[lie])  # 对非数字类型的数据进行编码
        ceshi_tezheng[lie] = biaoqian_bianmaqi[lie].transform(ceshi_tezheng[lie])  # 对测试集中的非数字类型数据进行编码

# 使用独热编码对非数字类型的数据进行转换
column_transformer = ColumnTransformer(transformers=[('encoder', OneHotEncoder(), [1, 2, 3, 4, 6, 7, 8, 10, 15])],remainder='passthrough')
xunlian_tezheng = column_transformer.fit_transform(xunlian_tezheng)  # 对训练集特征进行独热编码转换
ceshi_tezheng = column_transformer.transform(ceshi_tezheng)  # 对测试集特征进行独热编码转换

imputer = SimpleImputer(strategy='median')  # 使用中位数填充缺失值
xunlian_tezheng = imputer.fit_transform(xunlian_tezheng)  # 对训练集特征中的缺失值进行填充
ceshi_tezheng = imputer.transform(ceshi_tezheng)  # 对测试集特征中的缺失值进行填充

# 创建梯度提升树模型
from sklearn.ensemble import GradientBoostingClassifier
moxing = GradientBoostingClassifier(subsample=0.5)

# 进行15折交叉验证
from sklearn.model_selection import cross_val_predict
y_pred_proba = cross_val_predict(moxing, xunlian_tezheng, biaoqian, cv=15, method='predict_proba')[:, 1]  # 使用交叉验证预测概率

# 计算最后一折交叉验证的AUC
fold_size = int(len(biaoqian) / 15)
start_index = fold_size * (14)
end_index = len(biaoqian)
fpr, tpr, _ = roc_curve(biaoqian[start_index:end_index], y_pred_proba[start_index:end_index])  # 计算ROC曲线
val_auc = auc(fpr, tpr)  # 计算AUC值

# 画最后一折的ROC曲线
plt.plot(fpr, tpr, label=f"Fold 15 (AUC = {val_auc:.5f})")
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc='lower right')
# 保存ROC曲线图
plt.savefig('roc_curve15.png')

all_aucs = []
for i in range(15):
    start = i * fold_size
    end = min((i + 1) * fold_size, len(biaoqian))
    this_fold_y_pred_proba = y_pred_proba[start:end]
    fpr, tpr, _ = roc_curve(biaoqian[start:end], this_fold_y_pred_proba)
    this_auc = auc(fpr, tpr)
    all_aucs.append(this_auc)
best_fold_auc = max(all_aucs)

# 打印最高AUC分数
print(f"最高AUC分数为: {best_fold_auc:.5f}")

# 进行预测
moxing.fit(xunlian_tezheng, biaoqian)
ceshi_yuce_proba = moxing.predict_proba(ceshi_tezheng)[:, 1]  # 获取正类的概率值

# 将概率值保留两位小数
ceshi_yuce_proba_rounded = [round(prob, 2) for prob in ceshi_yuce_proba]

# 将预测结果保存到文件
ceshi_shuju['预测概率'] = ceshi_yuce_proba_rounded
ceshi_shuju['预测概率'].to_csv('jieguo_gailv.csv', index=False, header=False)