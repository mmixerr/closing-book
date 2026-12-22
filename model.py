from math import sin, cos, tan, radians, degrees


def model(m=0.238, L=0.40, b=0.30, rho=1.2, k=0.06162,
          theta0=80.787, dt=0.00001):
    # Масса в кг, длины в метрах, угол внутри программы в радианах
    g = 9.81
    I = m * L**2 / 3
    lam = 3 * rho * b * L**2 / (16 * m)
    theta = radians(theta0)
    w = 0
    t = 0
    time, angle, speed, acc = [], [], [], []

    while True:
        gravity = 3 * g * cos(theta) / (2 * L)
        air = lam * (1 + 2*cos(2*theta)) * w**2 / (2*sin(theta)**2)
        a = (gravity - air - k*w/I) / (1 + lam/tan(theta))

        time.append(t)
        angle.append(degrees(theta))
        speed.append(w)
        acc.append(a)

        if theta <= radians(1):
            break
        # Метод Эйлера. Последний шаг сокращаем до угла 1°.
        step = dt
        if w > 0 and theta - w*dt < radians(1):
            step = (theta - radians(1)) / w
            theta = radians(1)
        else:
            theta = theta - w*step
        w = w + a*step
        t = t + step
        if t > 10:
            raise ValueError("За 10 секунд обложка не дошла до 1°")

    return time, angle, speed, acc


if __name__ == "__main__":
    for name, rho, k in [("Без воздуха", 0, 0),
                         ("Воздух", 1.2, 0),
                         ("Воздух + k", 1.2, 0.06162),
                         ("Без воздуха + k", 0, 0.06162)]:
        t, q, w, a = model(rho=rho, k=k)
        print(name, round(t[-1]*1000, 2), "мс; максимум", round(max(w), 2), "рад/с")
