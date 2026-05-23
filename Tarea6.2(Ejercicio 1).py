import numpy as np
import matplotlib.pyplot as plt

# Definición de la EDO: dT/dx = -0.25(T - 25)
def f(x, T):
    return -0.25 * (T - 25)

# Método de Runge-Kutta de cuarto orden
def runge_kutta_4(f, x0, y0, x_end, h):
    x_vals = [x0]
    y_vals = [y0]
    
    x = x0
    y = y0
    
    print(f"{'x':>10} {'T_aprox':>15}")
    print(f"{x:10.4f} {y:15.6f}")
    
    while x < x_end:
        k1 = f(x, y)
        k2 = f(x + h/2, y + h/2 * k1)
        k3 = f(x + h/2, y + h/2 * k2)
        k4 = f(x + h, y + h * k3)
        
        y += h * (k1 + 2*k2 + 2*k3 + k4) / 6
        x += h
        
        x_vals.append(x)
        y_vals.append(y)
        
        print(f"{x:10.4f} {y:15.6f}")
    
    return x_vals, y_vals

# Parámetros iniciales
x0 = 0
T0 = 100
x_end = 2
h = 0.1

# Llamada al método de Runge-Kutta
x_vals, T_vals = runge_kutta_4(f, x0, T0, x_end, h)

# Solución analítica
def T_exact(x):
    return 25 + 75*np.exp(-0.25*x)

T_exact_vals = T_exact(np.array(x_vals))

# Cálculo de errores
errores = np.abs(np.array(T_vals) - T_exact_vals)

# Gráfica de la solución aproximada vs exacta
plt.figure(figsize=(8,5))
plt.plot(x_vals, T_vals, 'bo-', label="Solución RK4")
plt.plot(x_vals, T_exact_vals, 'r-', label="Solución analítica")
plt.xlabel("x (m)")
plt.ylabel("Temperatura T(x) [°C]")
plt.title("Transferencia de calor en un tubo - RK4 vs Exacta")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("runge_kutta4_calor.png")
plt.show()

# Gráfica de errores
plt.figure(figsize=(8,5))
plt.plot(x_vals, errores, 'go-', label="Error absoluto")
plt.xlabel("Iteración")
plt.ylabel("Error")
plt.title("Error absoluto en función de las iteraciones")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("runge_kutta4_errores.png")
plt.show()
