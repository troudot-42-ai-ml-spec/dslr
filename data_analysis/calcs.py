def count(data:list[float]) -> float:
    return len(data)

def mean(data: list[float]) -> float:
    return sum(data) / len(data)

def std(data: list[float]) -> float:
    return ((sum(x ** 2 for x in data) - len(data) * mean(data) ** 2) / (len(data) - 1)) ** 0.5

def min(data: list[float]) -> float:
    return sorted(data)[0]

def botq(data: list[float]) -> float:
    return sorted(data)[len(data) // 4]

def median(data: list[float]) -> float:
    return sorted(data)[len(data) // 2]

def topq(data: list[float]) -> float:
    return sorted(data)[(len(data) // 4) * 3]

def max(data: list[float]) -> float:
    return sorted(data)[-1]

def iqr(data: list[float]) -> float:
    return topq(data) - botq(data)

def skew(data: list[float]) -> float:
    return (3 *(mean(data) - median(data))) / std(data)

def kurt(data: list[float]) -> float:
    m = mean(data)
    return ((sum((x - m) ** 4 for x in data)) / len(data)) / (std(data) ** 4)

# def missv(data: list[float]) -> float:
#     return (mean(data * len(data))) - sum(data)

# def missp(data: list[float]) -> float:
#     return (len(data) / 10) * missv(data)
