# 별빛 슈터 (Star Shooter)

키보드로 우주선을 움직여 내려오는 적을 쏘는 세로 슈팅 게임입니다. 파이썬과 pygame-ce로 만들었고, 그림은 글자로 그린 픽셀 아트, 효과음은 코드로 직접 합성했습니다.

▶ **플레이**: https://내아이디.github.io/star-shooter/ (배포한 뒤 내 주소로 바꾸세요)

## 조작
| 키 | 하는 일 |
| --- | --- |
| 엔터 | 시작 · 다시 시작 |
| ← → ↑ ↓ | 이동 |
| 스페이스 | 발사 (누르고 있으면 연사) |

적을 맞히면 10점, 200점마다 레벨이 오르며 적이 더 빠르고 자주 나옵니다. 보라색 아이템을 먹으면 8초 동안 총알이 세 갈래로 나갑니다. 생명은 3개입니다.

## 실행
```bash
uv run main.py            # 내 컴퓨터에서 플레이
uv run pygbag .           # 웹 버전 확인: 브라우저에서 http://localhost:8000
uv run pygbag --build .   # build/web에 웹에 올릴 파일 만들기
python make_assets.py     # 효과음(assets/*.wav)을 다시 만들기
```

## 웹 배포 (GitHub Pages)
1. 이 폴더를 GitHub 저장소로 올립니다: `gh repo create star-shooter --public --source=. --push`
2. 저장소 Settings → Pages → Source를 **GitHub Actions**로 바꿉니다.
3. main에 push할 때마다 `.github/workflows/deploy.yml`이 웹용으로 묶어 올립니다.

#05 파이썬 게임 만들기 한번에 끝내기 실습 · ⓒ 2027 [SuanLab](https://suanlab.com) · [이수안컴퓨터연구소](https://www.youtube.com/@suanlab) | All Rights Reserved

## 테스트

`tests/`의 테스트로 프로젝트가 제대로 동작하는지 확인합니다.

```bash
uv run --with pytest pytest -q
```
