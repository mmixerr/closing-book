import numpy as np
import matplotlib.pyplot as plt
from model import time, angle, speed, acc

# В таблице идут номер кадра, время в секундах и угол в градусах
data = np.loadtxt("angle_360.csv", delimiter=",", skiprows=1)
t = data[:, 0] / 360  # номер кадра делим на частоту
q = data[:, 2]

# Берём по четыре кадра с каждой стороны от центрального
w = []
a = []
for i in range(4, len(q) - 4):
    x = t[i-4:i+5] - t[i]
    y = np.radians(q[i-4:i+5])
    A, B, C = np.polyfit(x, y, 2)
    w.append(-B)
    a.append(-2 * A)

print("Опыт, максимум скорости, рад/с:", round(max(w), 2))
end = np.array(a)[t[4:-4] > 0.600]
print("Опыт после 600 мс, минимум, рад/с²:", round(min(end), 1))

# Для скорости и ускорения крайние четыре кадра пропускаем
def graph(theory, t_exp, experiment, label):
    plt.figure()
    plt.plot(time, theory, label="Модель")
    plt.plot(t_exp, experiment, "r.", label="Опыт")
    plt.xlabel("Время, с")
    plt.ylabel(label)
    plt.legend()
    plt.grid()
    plt.tight_layout()

graph(angle, t, q, "Угол, °")
graph(speed, t[4:-4], w, "Скорость закрывания, рад/с")
graph(acc, t[4:-4], a, "Угловое ускорение, рад/с²")
plt.show()
