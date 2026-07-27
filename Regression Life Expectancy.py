# **PART 1**

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv('/content/Life Expectancy Data.csv')
df = df.drop(columns=['Country'])
le = LabelEncoder()
df['Status'] = le.fit_transform(df['Status'])
df.dropna(inplace=True)
df2 = df.copy()

df_train=df2.sample(frac=0.8, random_state=42)
df_test=df2.drop(df_train.index)


x_train = df_train[['Status', 'Adult Mortality','infant deaths','Alcohol','percentage expenditure','Hepatitis B','Measles ',' BMI ','under-five deaths ','Polio','Total expenditure','Diphtheria ',' HIV/AIDS','GDP','Population',' thinness 5-9 years','Income composition of resources','Schooling']].values
y_train = df_train['Life expectancy '].values

x_test = df_test[['Status', 'Adult Mortality','infant deaths','Alcohol','percentage expenditure','Hepatitis B','Measles ',' BMI ','under-five deaths ','Polio','Total expenditure','Diphtheria ',' HIV/AIDS','GDP','Population',' thinness 5-9 years','Income composition of resources','Schooling']].values
y_test = df_test['Life expectancy '].values

xmin = x_train.min(axis=0)
xmax = x_train.max(axis=0)
x_train = (x_train-xmin)/(xmax-xmin)
x_test = (x_test-xmin)/(xmax-xmin)

ymin = y_train.min(axis=0)
ymax = y_train.max(axis=0)
y_train = (y_train-ymin)/(ymax-ymin)
y_test = (y_test-ymin)/(ymax-ymin)


def cost_f(w,b,x,y):
    m = x.shape[0]
    f = x @ w + b
    cost = (1 / (2*m)) * np.sum((f - y) ** 2)
    return cost

W0 = np.ones(18)
b0=-10
print(cost_f(W0,b0,x_train,y_train))

def compute_grad(w,b,x,y):
  m=x.shape[0]
  n=w.shape[0]
  db=0
  y_pred = np.dot(x,w) + b
  error = y_pred - y
  dw=np.dot(error , x) * (1/m)
  db=np.sum(error) * (1/m)
  return dw , db

print(compute_grad(W0,b0,x_train,y_train))

def grad_des(w,b,x,y,iterss,alpha):
  n=w.shape[0]
  cost_hist =[]
  for i in range(iterss):
    D_w , d_b = compute_grad(w,b,x,y)
    w -= alpha*D_w
    b = b - d_b * alpha
    cost = cost_f(w,b,x,y)
    cost_hist.append(cost)
    if i%100 == 0:
      print(f'cost at {i} is {cost}')
  return w , b , cost_hist

iterss = 2000
alpha = 0.1
W=np.zeros(x_train.shape[1])
b=0
new_w , new_b , cost_h = grad_des(W, b, x_train, y_train, iterss , alpha)

plt.plot(np.arange(iterss) , cost_h)
print(cost_f(new_w , new_b , x_test ,y_test))

# **PART 2**

df1_train=df2.sample(frac=0.8, random_state=42)
df1_test=df2.drop(df1_train.index)

x_tr = df1_train['Adult Mortality'].values
y_tr = df1_train['Life expectancy '].values

x_te = df1_test['Adult Mortality'].values
y_te = df1_test['Life expectancy '].values


xmin = x_tr.min()
xmax = x_tr.max()
x_tr = (x_tr-xmin)/(xmax-xmin)
x_te = (x_te-xmin)/(xmax-xmin)

ymin = y_train.min(axis=0)
ymax = y_train.max(axis=0)
y_tr = (y_tr-ymin)/(ymax-ymin)
y_te = (y_te-ymin)/(ymax-ymin)



plt.scatter(x_tr , y_tr, label = 'train cases')
plt.scatter(x_te , y_te, label = 'test cases')
plt.legend()

degree_2 = np.polyfit(x_tr, y_tr, 2)
degree_3 = np.polyfit(x_tr, y_tr, 3)
degree_4 = np.polyfit(x_tr, y_tr, 4)
degree_5 = np.polyfit(x_tr, y_tr, 5)

poly_2 = np.poly1d(degree_2)
poly_3 = np.poly1d(degree_3)
poly_4 = np.poly1d(degree_4)
poly_5 = np.poly1d(degree_5)

Y_pred_2 = poly_2(x_tr)
Y_pred_3 = poly_3(x_tr)
Y_pred_4 = poly_4(x_tr)
Y_pred_5 = poly_5(x_tr)


plt.plot(x_tr, Y_pred_2, label='Degree 2 Polynomial', linestyle='--')
plt.plot(x_tr, Y_pred_3, label='Degree 3 Polynomial', linestyle='--')
plt.plot(x_tr, Y_pred_4, label='Degree 4 Polynomial', linestyle='--')
plt.plot(x_tr,Y_pred_5, label='Degree 5 Polynomial', linestyle='--')
plt.scatter(x_tr, y_tr, color='purple', label='Original Data')
plt.xlabel('x_train')
plt.ylabel('y_train')
plt.title('Polynomial Regression - Degrees 2 to 5')
plt.legend()

plt.show()


def function(x, alpha, beta, degree):
  y_pred = alpha * (x**degree) +beta
  return y_pred


beta = 1
alpha = 0.5
y_pred=function(x_tr,alpha,beta,2)
print(y_pred)


def compute_cost(x,y,alpha,beta,degree):
  y_pred = function(x, alpha, beta, degree)
  cost_MSE =0.5* np.sum(((y_pred - y)**2))
  return cost_MSE

print(compute_cost(x_tr,y_tr,alpha,beta,2))

#m=1
def comp_grad(x, y, alpha, beta, degree):
    y_pred = function(x, alpha, beta, degree)
    error = y_pred - y
    dj_alpha = error * (x**degree)
    dj_beta = error
    return dj_alpha, dj_beta


print(comp_grad(x_tr , y_tr , alpha , beta , 2))


def grad_d(x,y,alpha,beta,degree,iterss,rate):
  cost_history =[]
  for i in range(iterss):
    dj_alpha , dj_beta = comp_grad(x,y,alpha,beta,degree)
    alpha -= dj_alpha * rate
    beta-= dj_beta * rate
    costt = compute_cost(x,y,alpha,beta,degree)
    cost_history.append(costt)
    if i%100 == 0:
      print(f'at iterss {i} cost is {costt}')
  return alpha , beta , cost_history


iterss=3000
rate=0.1
print(grad_d(x_tr,y_tr,alpha,beta,2,iterss,rate))

new_alp , new_bet , cost_hi = grad_d(x_tr, y_tr, alpha, beta, 2,iterss ,rate)

print(compute_cost(x_te, y_te, new_alp, new_bet, 2))

def compute_cst(Y_pred , y):
  cost = np.sum((Y_pred - y)**2) * 0.5
  return cost


Y_pred2_test = poly_2(x_te)
Y_pred3_test = poly_3(x_te)
Y_pred4_test = poly_4(x_te)
Y_pred5_test = poly_5(x_te)

d2_cost = compute_cst(Y_pred2_test, y_te)
d3_cost = compute_cst(Y_pred3_test, y_te)
d4_cost = compute_cst(Y_pred4_test, y_te)
d5_cost = compute_cst(Y_pred5_test, y_te)
print(d2_cost, d3_cost, d4_cost, d5_cost)

y_pred_test = function(x_te, new_alp, new_bet, 2)

mse = np.mean((y_te - y_pred_test) ** 2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(y_te - y_pred_test))

print("MSE:", mse)
print("RMSE:", rmse)
print("MAE:", mae)