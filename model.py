import pandas as pd
from sklearn.preprocessing import StandardScaler,LabelEncoder
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split

df = pd.read_csv('Clean_laptop_data.csv')
df.drop(columns=['Unnamed: 0'], inplace=True)

X = df.drop('Price', axis=1)
y = df['Price']

from sklearn.preprocessing import LabelEncoder
import joblib

Company_le = LabelEncoder()
X['Company'] = Company_le.fit_transform(X['Company'])
joblib.dump(Company_le, 'Company_le.pkl')


TypeName_le = LabelEncoder()
X['TypeName'] = TypeName_le.fit_transform(X['TypeName'])
joblib.dump(TypeName_le, 'TypeName_le.pkl')


MemoryType_le = LabelEncoder()
X['MemoryType'] = MemoryType_le.fit_transform(X['MemoryType'])
joblib.dump(MemoryType_le, 'MemoryType_le.pkl')


GpuBrand_le = LabelEncoder()
X['GpuBrand'] = GpuBrand_le.fit_transform(X['GpuBrand'])
joblib.dump(GpuBrand_le, 'GpuBrand_le.pkl')


OS_le = LabelEncoder()
X['OS'] = OS_le.fit_transform(X['OS'])
joblib.dump(OS_le, 'OS_le.pkl')


CpuBrand_le = LabelEncoder()
X['CpuBrand'] = CpuBrand_le.fit_transform(X['CpuBrand'])
joblib.dump(CpuBrand_le, 'CpuBrand_le.pkl')


X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.4)

model = XGBRegressor(
    n_estimators=16,   
    max_depth=3,       
    learning_rate=0.28,     
    subsample=0.75
)

model.fit(X_train, y_train)

train_score = model.score(X_train, y_train) * 100
test_score = model.score(X_test, y_test) * 100

print(f"{train_score:.2f}%")
print(f"{test_score:.2f}%")

joblib.dump(model,'XGB.pkl')