# 성적표 만들기 (리팩터링 전) — #13 소프트웨어 공학 한번에 끝내기
# 일부러 「냄새 나는」 코드로 썼습니다. 동작은 하지만 고치기 · 테스트하기 · 읽기가 어렵습니다.
# 이 파일은 고치지 않고 그대로 두고, gradebook.py가 같은 일을 깔끔하게 합니다.
import sys

d = []
f = open(sys.argv[1] if len(sys.argv) > 1 else "data/scores.csv", encoding="utf-8")
for l in f.readlines()[1:]:
    x = l.strip().split(",")
    d.append([x[0], int(x[1]), int(x[2]), int(x[3])])


def proc(d):
    r = []
    for s in d:
        t = s[1] + s[2] + s[3]
        a = t / 3
        if a > 90:
            g = "A"
        elif a > 80:
            g = "B"
        elif a > 70:
            g = "C"
        elif a > 60:
            g = "D"
        else:
            g = "F"
        r.append([s[0], t, round(a, 1), g])
    r.sort(key=lambda z: -z[2])
    return r


res = proc(d)
print("이름  총점  평균  학점")
for i in range(len(res)):
    print(res[i][0], res[i][1], res[i][2], res[i][3])
tot = 0
for i in range(len(res)):
    tot = tot + res[i][2]
print("반 평균", round(tot / len(res), 1))
cnt = 0
for i in range(len(res)):
    if res[i][3] == "A":
        cnt = cnt + 1
print("A 학점", cnt, "명")
