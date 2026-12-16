# #15 도커와 클라우드 배포 한번에 끝내기

> 3단계 · 웹·DB·클라우드·데이터 엔지니어링 · 한번에 끝내기 · One-Shot Learning 2027

- 영상: (공개 후 링크)
- 노트북: [notebook.ipynb](notebook.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/suanlab/One-Shot-Learning/blob/main/episodes/15-docker-cloud/notebook.ipynb)
- 슬라이드: [slides/](slides/)
- 실습 프로젝트: [project/study-notes/](project/study-notes/) (`docker compose up --build`)

## 이 강의에서 만들 것
#14의 「스터디 노트」를 도커 이미지로 포장해 어디서나 똑같이 도는 배포 가능한 서비스로 만듭니다. IaaS · PaaS · 서버리스로 클라우드에서 맡기는 범위를 보고, unshare로 네임스페이스를 직접 만들어 컨테이너의 원리를 확인합니다. 레이어 캐시를 생각한 Dockerfile, 포트 · 볼륨 · compose.yaml, 환경 변수로 뺀 설정과 이미지 밖의 비밀, 레지스트리 · 로드 밸런서 · HTTPS 배포, GitHub Actions 자동 배포와 블루 · 그린 롤백, 헬스 체크 · JSON 로그 · 부하 시험 · 자동 확장, 비용 어림, AI가 쓴 Dockerfile 검토까지 다룹니다.

## 학습 목표
1. IaaS · PaaS · 서버리스의 차이와, 클라우드에서 내가 맡는 일을 설명한다.
2. 컨테이너가 가상 머신과 어떻게 다른지, 리눅스가 어떻게 격리하는지 설명한다.
3. 레이어와 캐시를 생각해 Dockerfile을 쓰고, 컨테이너를 실행 · 연결 · 저장한다.
4. 설정과 비밀을 코드 밖(환경 변수)으로 빼고, 클라우드에 배포하는 흐름을 이해한다.
5. CI/CD로 테스트 → 빌드 → 배포를 자동화하고, 로그 · 헬스 체크 · 지연 시간으로 운영한다.
6. Kubernetes가 원하는 상태를 지키는 방식(조율 루프 · 롤링 업데이트 · HPA)을 시뮬레이션으로 설명한다.
7. 배포 비용을 어림하고, AI가 만든 Dockerfile을 검토한다.

## 선수 지식
#02 개발 환경(터미널), #09 운영체제(프로세스), #11 네트워크(포트 · DNS · HTTPS), #13 소프트웨어 공학(CI · pytest), #14 웹 개발(스터디 노트). 도커는 설치하지 않아도 노트북이 돌아갑니다.

## 챕터
| 챕터 | 영상 시간 |
| --- | --- |
| 오프닝: 내 컴퓨터에서는 되는데요 | |
| 클라우드란 무엇인가 | |
| 컨테이너의 원리 | |
| 도커 이미지와 Dockerfile | |
| 컨테이너 실행과 Compose | |
| 설정과 비밀 | |
| 클라우드에 배포하기 | |
| CI/CD 자동 배포 | |
| 운영: 로그 · 모니터링 · 확장 | |
| Kubernetes: 원하는 상태를 지키기 | 20분 |
| 비용 관리 | |
| AI와 배포 | |
| 실습: 스터디 노트 배포하기 | |
| 정리 | |
