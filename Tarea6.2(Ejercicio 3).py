import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Definición del sistema de EDOs:
# dy1/dt = y2
# dy2/dt = -2y2 - 5y1
def f(t, y1, y2):
    dy1 = y2
    dy2 = -2*y2 - 5*y1
    return dy1, dy2

# Condiciones iniciales
t0 = 0
y1_0 = 1
y2_0 = 0
tf = 5
h = 0.1
n = int((tf - t0) / h)

# Inicialización de listas para almacenar resultados
t_vals = [t0]
y1_vals = [y1_0]
y2_vals = [y2_0]

# Método de Euler
t = t0
y1 = y1_0
y2 = y2_0
for i in range(n):
    dy1, dy2 = f(t, y1, y2)
    y1 = y1 + h * dy1
    y2 = y2 + h * dy2
    t = t + h
    t_vals.append(t)
    y1_vals.append(y1)
    y2_vals.append(y2)

# Solución analítica (posición y1)
# La ecuación característica: r^2 + 2r + 5 = 0 → r = -1 ± 2i
# Solución: y(t) = e^(-t)(cos(2t) + 0.5 sin(2t))
def y1_exact(t):
    return np.exp(-t) * (np.cos(2*t) + 0.5*np.sin(2*t))

y1_exact_vals = y1_exact(np.array(t_vals))

# Cálculo de errores
errores = np.abs(np.array(y1_vals) - y1_exact_vals)

# Guardar resultados en archivo CSV
data = {
    "t": t_vals,
    "y1_aproximada": y1_vals,
    "y1_exacta": y1_exact_vals,
    "Error_abs": errores
}
df = pd.DataFrame(data)
csv_path = "euler_resorte_amortiguado.csv"
df.to_csv(csv_path, index=False)

# Gráfica de la trayectoria (posición vs tiempo)
plt.figure(figsize=(8, 5))
plt.plot(t_vals, y1_vals, 'o-', label='Solución aproximada (Euler)', color='blue')
plt.plot(t_vals, y1_exact_vals, '-', label='Solución analítica', color='red')
plt.title('Dinámica de un resorte amortiguado')
plt.xlabel('t (s)')
plt.ylabel('Posición y1(t)')
plt.grid(True)
plt.legend()
plt.savefig("resorte_amortiguado_solucion.png")
plt.show()

# Gráfica de errores
plt.figure(figsize=(8, 5))
plt.plot(t_vals, errores, 'o-', color='green', label='Error absoluto')
plt.title('Error absoluto en función de las iteraciones')
plt.xlabel('Iteración')
plt.ylabel('Error')
plt.grid(True)
plt.legend()
plt.savefig("resorte_amortiguado_errores.png")
plt.show()
