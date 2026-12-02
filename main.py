# Librerias 

import pandas as pd 
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import joblib 
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
#cargamos el dataset

df = pd.read_csv(r'data\Data_empleados_historico.csv')

""" 
LIMPIEZA DE DATOS 

"""
df.dtypes
df.shape
df.isnull().sum()
df.duplicated().sum()

#Coumna Unnamed: 0

df = df.drop(columns = ['Unnamed: 0'])

#Columna educacion 

df[df['educacion'].isnull()]
df[~df['educacion'].isnull()]

df['educacion'].value_counts(dropna=False)

df['educacion'] = df['educacion'].fillna('Universitaria')

#Columna sexo
df.isnull().sum()
df['sexo'].value_counts(dropna=False)
df = df.drop(columns=['sexo'])

#Columna implicacion 

df['implicacion'].value_counts(dropna=False)
df[df['implicacion'].isnull()]

plt.figure(figsize=(10,6))
sns.countplot(data = df, x = 'implicacion')

df['implicacion'] = df['implicacion'].fillna('Alta')


#Columna satisfaccion en el trabajo 

df['satisfaccion_trabajo'].value_counts(dropna=False)

plt.figure(figsize=(10,6))
sns.countplot(data = df, x = 'satisfaccion_trabajo')

df['satisfaccion_trabajo'] = df['satisfaccion_trabajo'].fillna('Alta')

#Columna conciliacion 

df['conciliacion'].value_counts(dropna=False)
df = df.drop(columns=['conciliacion'])

#Columna años en puesto 

df['anos_en_puesto'].value_counts(dropna=False)
df = df.drop(columns=['anos_en_puesto'])

df_clean = df.copy()

joblib.dump(df_clean, r'salidas\df_clean.pkl')

#Fase 2

# Cargar los datos limpios
df = joblib.load('salidas/df_clean.pkl')

# Transformar la variable 'abandono' a numérica (1 para Yes, 0 para No)
df['abandono'] = df['abandono'].replace({'Yes': 1, 'No': 0}).astype(int)

# Seleccionar variables de mayor relevancia (eliminar ID y columnas irrelevantes)
variables_eliminar = ['id', 'Unnamed: 0']
df = df.drop(columns=[col for col in variables_eliminar if col in df.columns])

# Convertir variables categóricas en dummys
df = pd.get_dummies(df, drop_first=True)

# Dividir en variables predictoras (X) y variable objetivo (y)
X = df.drop(columns=['abandono'])
y = df['abandono']

# Dividir en conjunto de entrenamiento (80%) y prueba (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Normalizar los datos
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Guardar el scaler para usarlo en la aplicación del modelo
joblib.dump(scaler, 'salidas/scaler.pkl')

#---------------------------------------------------------------------------------------

# Entrenar modelo de Regresión Logística
modelo = LogisticRegression()
modelo.fit(X_train_scaled, y_train)

# Guardar el modelo entrenado
joblib.dump(modelo, 'salidas/modelo_logistico.pkl')

# Evaluación del modelo
y_pred = modelo.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nMatriz de Confusión:\n", confusion_matrix(y_test, y_pred))
print("\nReporte de Clasificación:\n", classification_report(y_test, y_pred))

# Entrenar modelo de Regresión Logística
modelo_logistico = LogisticRegression()
modelo_logistico.fit(X_train_scaled, y_train)

# Guardar el modelo entrenado
joblib.dump(modelo_logistico, 'salidas/modelo_logistico.pkl')

# Evaluación del modelo de Regresión Logística
y_pred_logistico = modelo_logistico.predict(X_test_scaled)

print("Accuracy (Regresión Logística):", accuracy_score(y_test, y_pred_logistico))
print("\nMatriz de Confusión:\n", confusion_matrix(y_test, y_pred_logistico))
print("\nReporte de Clasificación:\n", classification_report(y_test, y_pred_logistico))

# Entrenar modelo de Random Forest
modelo_rf = RandomForestClassifier(n_estimators=100, random_state=42)
modelo_rf.fit(X_train, y_train)

# Guardar el modelo entrenado
joblib.dump(modelo_rf, 'salidas/modelo_random_forest.pkl')

# Evaluación del modelo de Random Forest
y_pred_rf = modelo_rf.predict(X_test)

print("\nAccuracy (Random Forest):", accuracy_score(y_test, y_pred_rf))
print("\nMatriz de Confusión:\n", confusion_matrix(y_test, y_pred_rf))
print("\nReporte de Clasificación:\n", classification_report(y_test, y_pred_rf))

#---------------------------------------------------------------------------------------

#---------------------------------Modelo optimizado para más exactitud---------------------------
#-----------------------------------------Regresión logística------------------------------------

df = joblib.load('salidas/df_clean.pkl') 
# Transformar la variable 'abandono' a numérica
df['abandono'] = df['abandono'].replace({'Yes': 1, 'No': 0}).astype(int)

# Eliminar columnas irrelevantes si es que existen
variables_eliminar = ['id', 'Unnamed: 0']
df = df.drop(columns=[col for col in variables_eliminar if col in df.columns])

# Convertir variables categóricas en dummys
df = pd.get_dummies(df, drop_first=True)

# Dividir en variables predictoras (X) y variable objetivo (y)
X = df.drop(columns=['abandono'])
y = df['abandono']

# Dividir en conjunto de entrenamiento y prueba (80%-20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Normalizar los datos
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Optimización de hiperparámetros con GridSearchCV
param_grid = {'C': [0.01, 0.1, 1, 10, 100]}  # C controla la regularización
log_reg = LogisticRegression(class_weight='balanced', max_iter=500, random_state=42)
grid_search = GridSearchCV(log_reg, param_grid, cv=5, scoring='recall')  # Optimizar para recall
grid_search.fit(X_train_scaled, y_train)

# Mejor modelo encontrado
best_model = grid_search.best_estimator_

# Evaluación del modelo optimizado
y_pred_optimized = best_model.predict(X_test_scaled)
accuracy_optimized = accuracy_score(y_test, y_pred_optimized)
report_optimized = classification_report(y_test, y_pred_optimized)

# Mostrar resultados
print(f"Accuracy Optimizado: {accuracy_optimized}")
print("\nReporte de Clasificación Optimizado:\n", report_optimized)

# Guardar el modelo optimizado
joblib.dump(best_model, 'salidas/modelo_logistico_optimizado.pkl')
#----------------------------------------------------------------------------------------------

# ---------------------- Análisis de Resultados ----------------------

# Identificar variables más influyentes en Regresión Logística
coeficientes = pd.DataFrame({'Variable': X.columns, 'Coeficiente': best_model.coef_[0]})
coeficientes = coeficientes.sort_values(by='Coeficiente', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Coeficiente', y='Variable', data=coeficientes, hue='Variable', legend=False, palette='coolwarm')
plt.title('Importancia de Variables - Regresión Logística')
plt.show()

# Matriz de Confusión más precisa
def plot_confusion_matrix(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Abandono', 'Abandono'], yticklabels=['No Abandono', 'Abandono'])
    plt.xlabel('Predicción')
    plt.ylabel('Real')
    plt.title(title)
    plt.show()

plot_confusion_matrix(y_test, y_pred_optimized, 'Matriz de Confusión - Regresión Logística Optimizada')

#-----------------------------------Aplicación del Modelo---------------------------------------

# Cargar la base de empleados actuales
df_actuales = pd.read_csv(r'data/Data_empleados_actuales_2024.csv')

# Cargar el modelo optimizado y el scaler
modelo = joblib.load('salidas/modelo_logistico_optimizado.pkl')
scaler = joblib.load('salidas/scaler.pkl')

# Transformaciones de los datos (mismas que se aplicaron en la base histórica)
df_actuales = df_actuales.drop(columns=['id', 'Unnamed: 0'], errors='ignore') 
df_actuales = pd.get_dummies(df_actuales, drop_first=True)  

# Asegurar que las columnas coincidan con el modelo
columnas_modelo = X.columns
df_actuales = df_actuales.reindex(columns=columnas_modelo, fill_value=0)

# Normalizar los datos
X_actuales_scaled = scaler.transform(df_actuales)

# Hacer predicciones
predicciones = modelo.predict(X_actuales_scaled)
predicciones_proba = modelo.predict_proba(X_actuales_scaled)[:, 1]  # Probabilidad de abandono

# Agregar predicciones al DataFrame
df_actuales['abandono_predicho'] = predicciones
df_actuales['probabilidad_abandono'] = predicciones_proba

# Guardar resultados
df_actuales.to_csv('salidas/predicciones_empleados_actuales.csv', index=False)

print("Predicciones guardadas en 'salidas/predicciones_empleados_actuales.csv'")

""" 
RESPUESTA A PREGUNTAS

"""

df_clean.columns


#1. CUANTOS ABANDONANONAN --
#Han abandonado la empresa 216 personas, lo cual representa el 21.6% de los empleados

df_clean['abandono'].value_counts()

plt.figure(figsize=(10,6))
sns.countplot(data = df_clean, x = 'abandono',hue='abandono')

#2. QUE TIPOS DE PERSONAS DEJAN LA EMPRESA 
#3. NUVEL DE ESCOLARIDAD DE LAS PERSONAS QUE DEJAN LA EMPRESA

"""En general se observa que la probabilidad de abandono es mayor en personas que sean:
-solteras
-con poca experiencia laboral
-de formacion universitaria
-que pertenezcan al departamento de ventas o investigacion 
-viajen raramente 
"""

df_tipo_persona = df_clean[df_clean['abandono'] == 'Yes']

df_tipo_persona.hist(figsize=(20, 10))

fig, axes = plt.subplots(nrows=4, ncols=3, figsize=(20, 20))
axes = axes.flatten()

for i, column in enumerate(df_tipo_persona.columns[:len(axes)]):
    if column != 'abandono':
        df_tipo_persona.groupby([column, 'abandono']).size().unstack().plot(kind='bar', stacked=True, ax=axes[i])
        axes[i].set_title(f'Abandono según {column}')
        axes[i].set_ylabel('Cantidad de personas')

plt.tight_layout()
plt.show()

#Distribucion variables numericas

numeric_columns = df_clean.select_dtypes(include=[np.number]).columns

# Histograma de variables numéricas
df_clean[numeric_columns].hist(figsize=(20, 10), bins=30)
plt.tight_layout()
plt.show()


#4. LA DISTANCIA A CASA INFLUYE EN EL ABANDONO DE LA EMPRESA

"""La distancia a casa no influye en el abandono de la empresa, podemos observar que hay un gran numero de personas que abandonan
el trabajo y viven cerca de la empresa, pero tambien hay un gran numero de personas que abandonan y viven lejos de la empresa"""

#5 ESTADO CIVIL

"""Las personas solteras son las que mas abandonan la empresa, seguidas de las casadas y por ultimo las divorciadas"""

#Los que hacen horas extras abandonan mas la empresa? 

df.dtypes
df_tipo_persona['horas_extra'].value_counts(dropna=False)

plt.figure(figsize=(10,6))
sns.countplot(data = df_tipo_persona, x = 'horas_extra')    

"""Las horas extra no influyen en el abandono de la empresa, ya que hay un numero similar de personas que abandonan y no hacen horas extra"""

#6 Que puestos abandonan mas 

"""los puestos que mas abandonan son los ingenieros de software y los ingenieros de sistemas"""

#7 Cuanto ganan las personas que abandonan en comparacion a los que no abandona

"""

Las personas que abandonan el trabajo ganan en promedio un salario mensual de : 4.814,58 dolares
Las personas que no abandonan el trabajo ganan en promedio un salario mensual de : 7091,57 dolares

"""
df_salario = df_clean.copy()
df_salario.columns
df_salario['salario_mes'].value_counts(dropna=False)

df_salario_abandono = df_salario[df_salario['abandono'] == 'Yes']
df_salario_no_abandono = df_salario[df_salario['abandono'] == 'No']

salario_abandono = np.mean(df_salario_abandono['salario_mes'])
salario_no_abandono = np.mean(df_salario_no_abandono['salario_mes'])


#8 Correlaciones entre abandono y demas variables 

"""
Dentro de las variables numericas contemplada no se observa ninguna variable que tenga una relacion fuerte con el abandono de la empresa,
sin embargo se observa que la variable que mas se relaciona con el numero de empresas anteriores

Por otro lado en las variables categoricas se observa que las personas que mas abandonan la empresa son las que tienen un nivel de educacion universitaria
y las que tienen un nivel de satisfaccion en el trabajo alta

"""

df_clean2 = df_clean.copy()
df_clean2['abandono'] = df_clean2['abandono'].replace({'Yes': 1, 'No': 0}).astype(int)


df_var_corr = df_clean2.select_dtypes(include=[np.number])
df_var_corr.columns

correlation = df_var_corr.corr()
plt.figure(figsize=(20, 10))
sns.heatmap(correlation, annot=True, cmap='coolwarm')
plt.show()

correlation['abandono'].sort_values(ascending=False)