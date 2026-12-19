from math import sin, cos, tan, radians, degrees

# Все длины в метрах, масса в килограммах
m = 0.238
L = 0.40
b = 0.30
rho = 1.2
g = 9.81
dt = 0.00001
theta = radians(80.787)
w = 0
t = 0
lam = 3 * rho * b * L**2 / (16 * m)

# Списки для графиков
time = []
angle = []
speed = []
acc = []

while theta > radians(1):
    # Считаем ускорение в сторону закрытия
    gravity = 3 * g * cos(theta) / (2 * L)
    air = lam * (1 + 2*cos(2*theta)) * w**2 / (2 * sin(theta)**2)
    a = (gravity - air) / (1 + lam / tan(theta))

    time.append(t)
    angle.append(degrees(theta))
    speed.append(w)
    acc.append(a)

    # Метод Эйлера
    theta = theta - w * dt
    w = w + a * dt
    t = t + dt

print("Время до 1 градуса, мс:", round(t * 1000, 2))
print("Максимум скорости, рад/с:", round(max(speed), 2))
print("Минимум ускорения, рад/с²:", round(min(acc), 1))
