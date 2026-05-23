import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Parámetros del circuito
V = 10       # Voltaje de la fuente (V)
R = 1000     # Resistencia (Ω)
C = 0.001    # Capacitancia (F)

# Definición de la EDO: dq/dt = (V - q/C)/R
def f(t, q):
    return (V - q/C) / R

# Condiciones iniciales
t0 = 0
q0 = 0
tf = 1
h = 0.05
n = int((tf - t0) / h)

# Inicialización de listas para almacenar resultados
t_vals = [t0]
q_vals = [q0]

# Método de Euler
t = t0
q = q0
for i in range(n):
    q = q + h * f(t, q)
    t = t + h
    t_vals.append(t)
    q_vals.append(q)

# Solución analítica
def q_analitica(t):
    return C*V * (1 - np.exp(-t/(R*C)))

q_exact = q_analitica(np.array(t_vals))

# Cálculo de errores
errores = np.abs(np.array(q_vals) - q_exact)

# Guardar resultados en archivo CSV
data = {
    "t": t_vals,
    "q_aproximada": q_vals,
    "q_exacta": q_exact,
    "Error_abs": errores
}
df = pd.DataFrame(data)
csv_path = "euler_capacitor_RC.csv"
df.to_csv(csv_path, index=False)

# Gráfica de la solución aproximada vs exacta
plt.figure(figsize=(8, 5))
plt.plot(t_vals, q_vals, 'o-', label='Solución aproximada (Euler)', color='blue')
plt.plot(t_vals, q_exact, '-', label='Solución analítica', color='red')
plt.title('Carga de un capacitor en un circuito RC - Método de Euler')
plt.xlabel('t (s)')
plt.ylabel('Carga q(t) [C]')
plt.grid(True)
plt.legend()
plt.savefig("euler_capacitor_RC_solucion.png")
plt.show()

# Gráfica de errores
plt.figure(figsize=(8, 5))
plt.plot(t_vals, errores, 'o-', color='green', label='Error absoluto')
plt.title('Error absoluto en función de las iteraciones')
plt.xlabel('Iteración')
plt.ylabel('Error')
plt.grid(True)
plt.legend()
plt.savefig("euler_capacitor_RC_errores.png")
plt.show()
