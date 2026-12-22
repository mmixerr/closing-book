import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline
from pathlib import Path
from model import model

# Измерения из Tracker
data = np.loadtxt("angle_360.csv", delimiter=",", skiprows=1)
t = data[:, 0] / 360
q = data[:, 2]
frames = np.loadtxt("frames.csv", delimiter=",", skiprows=1)
sigma = np.std(frames[frames[:, 2] < 0, 3], ddof=1)

# Скорость и ускорение по девяти соседним кадрам.
# Углы меньше 3 градусов не используем в производных.
t9, q9, w9, a9 = [], [], [], []
for i in range(4, len(q)-4):
    if min(q[i-4:i+5]) < 3:
        continue
    x = t[i-4:i+5] - t[i]
    A, B, C = np.polyfit(x, np.radians(q[i-4:i+5]), 2)
    t9.append(t[i])
    q9.append(q[i])
    w9.append(-B)
    a9.append(-2*A)

# Для ускорения дополнительно сглаживаем сам угол.
# Ошибка сглаживания примерно равна разбросу до отпускания.
mask = q >= 3
ts = t[mask]
qs = np.radians(q[mask])
spline = UnivariateSpline(ts, qs, k=5, s=len(ts)*np.radians(sigma)**2)
tx = np.linspace(ts[4], ts[-5], 1800)
qx = np.degrees(spline(tx))
wx = -spline.derivative(1)(tx)
ax = -spline.derivative(2)(tx)

variants = [("Без воздуха", 0, 0, "#777777", "--"),
            ("Воздух", 1.2, 0, "#8291a5", "--"),
            ("Воздух + k", 1.2, 0.06162, "#1769aa", "-"),
            ("Без воздуха + k", 0, 0.06162, "#8651a5", ":")]
results = []
for name, rho, k, color, line in variants:
    T, Q, W, A = model(rho=rho, k=k)
    results.append((name, np.array(T), np.array(Q), np.array(W),
                    np.array(A), color, line))

Path("graphs").mkdir(exist_ok=True)


def finish(fig, filename):
    for p in fig.axes:
        p.grid(alpha=0.3)
        p.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig("graphs/" + filename, dpi=145)
    plt.close(fig)


fig, p = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
p[0].plot(t*1000, q, ".", ms=3, color="#e87731", label="Трекинг")
p[1].plot(np.array(t9)*1000, w9, color="#e87731", label="Опыт, 9 кадров")
for name, T, Q, W, A, color, line in results:
    p[0].plot(T*1000, Q, color=color, ls=line, label=name)
    mask = Q >= 3
    p[1].plot(T[mask]*1000, W[mask], color=color, ls=line, label=name)
p[0].set_ylabel("Угол, градусы")
p[1].set_ylabel("Скорость, рад/с")
p[1].set_xlabel("Время, мс")
finish(fig, "01_motion.png")

fig, p = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
p[0].plot(tx*1000, ax, color="#e87731", lw=2, label="Опыт, сплайн")
for name, T, Q, W, A, color, line in results[1:]:
    mask = Q >= 3
    p[0].plot(T[mask]*1000, A[mask], color=color, ls=line, label=name)
p[1].plot(np.array(t9)*1000, a9, color="#c0c0c0", label="Окно 9 кадров")
p[1].plot(tx*1000, ax, color="#e87731", lw=2, label="Сплайн")
p[0].set_ylabel("Ускорение, рад/с²")
p[1].set_ylabel("Ускорение, рад/с²")
p[1].set_xlabel("Время, мс")
finish(fig, "02_acceleration.png")

fig, p = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
p[0].plot(q9, w9, color="#e87731", label="Опыт, 9 кадров")
p[1].plot(qx, ax, color="#e87731", label="Опыт, сплайн")
for name, T, Q, W, A, color, line in results[1:]:
    mask = Q >= 3
    p[0].plot(Q[mask], W[mask], color=color, ls=line, label=name)
    p[1].plot(Q[mask], A[mask], color=color, ls=line, label=name)
p[0].set_ylabel("Скорость, рад/с")
p[1].set_ylabel("Ускорение, рад/с²")
p[1].set_xlabel("Угол, градусы")
p[1].invert_xaxis()
finish(fig, "03_angle.png")

# Моменты сил в расчёте при фиксированном k.
name, T, Q, W, A, color, line = results[2]
mask = Q >= 3
I = 0.238*0.40**2/3
Mg = 0.238*9.81*0.40/2*np.cos(np.radians(Q))
Mk = 0.06162*W
Mp = Mg - Mk - I*A
fig, p = plt.subplots(figsize=(8, 5))
p.plot(Q[mask], Mg[mask], label="Тяжесть")
p.plot(Q[mask], Mp[mask], label="Давление воздуха")
p.plot(Q[mask], Mk[mask], label="Доп. сопротивление")
p.set_xlabel("Угол, градусы")
p.set_ylabel("Момент, Н·м")
p.invert_xaxis()
finish(fig, "04_moments.png")

# Предсказание для других масс. Новых точек опыта здесь нет.
masses = np.linspace(0.10, 0.50, 41)
fig, p = plt.subplots(figsize=(8, 5))
for name, rho, k, color, line in variants[1:]:
    times = []
    for mass in masses:
        T, Q, W, A = model(m=mass, rho=rho, k=k, dt=0.00005)
        times.append(T[-1]*1000)
    p.plot(masses*1000, times, color=color, ls=line, label=name)
p.set_xlabel("Масса обложки, г")
p.set_ylabel("Время до 1°, мс")
finish(fig, "05_mass.png")

# Разность углов в теории и опыте в пределах общего времени.
fig, p = plt.subplots(figsize=(8, 5))
for name, T, Q, W, A, color, line in results[1:]:
    mask = t <= T[-1]
    p.plot(t[mask]*1000, np.interp(t[mask], T, Q)-q[mask],
           color=color, ls=line, label=name)
p.axhline(0, color="gray", lw=1)
p.set_xlabel("Время, мс")
p.set_ylabel("Угол расчёта минус угол опыта, °")
finish(fig, "06_residual.png")
print("Графики сохранены в папке graphs")
print("СКО угла до отпускания:", round(sigma, 4), "градусов")
print("Ускорение в конце доступного участка:", round(ax[-1], 1), "рад/с²")
