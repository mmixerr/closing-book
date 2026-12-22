from model import model
import numpy as np

# Модель сравниваем по времени прохождения четырёх углов.
# Остальное видео в подборе k не участвует.
data = np.loadtxt("angle_360.csv", delimiter=",", skiprows=1)
te = data[:, 0] / 360
qe = data[:, 2]
levels = [75, 60, 45, 30]


def crossing(t, q, level):
    for i in range(1, len(q)):
        if q[i] <= level < q[i-1]:
            return t[i-1] + (q[i-1]-level)/(q[i-1]-q[i])*(t[i]-t[i-1])
    raise ValueError("Угол не достигнут")


target = [crossing(te, qe, q) for q in levels]


def error(k):
    t, q, w, a = model(k=k, dt=0.00005)
    return sum((crossing(t, q, level)-value)**2
               for level, value in zip(levels, target))


# Сначала широкий перебор, затем уточнение.
best = min(np.arange(0, 0.101, 0.002), key=error)
best = min(np.arange(best-0.002, best+0.0021, 0.0001), key=error)
best = min(np.arange(best-0.0001, best+0.00011, 0.00001), key=error)
print("k примерно равен", round(best, 5), "Н·м·с")
