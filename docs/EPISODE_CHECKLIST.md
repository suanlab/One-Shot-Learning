# 편당 제작 체크리스트

공개일(D)을 기준으로 거꾸로 진행합니다. 항상 녹화본 4편 이상을 비축합니다.

## D-6주 · 설계
- [ ] 설계서 확정: 학습 목표, 선수 지식, 챕터 구성과 시간, 실습 프로젝트 정의
- [ ] `uv run scripts/new_episode.py NN name "[주제] 한번에 끝내기" --stage S --chapters "챕터1, 챕터2, ..."`로 폴더 생성 (표지·목차·챕터 셀·README 표가 함께 만들어짐)
- [ ] 주제를 나누지 않습니다. 길어지면 챕터를 늘리고, 녹화는 챕터 단위로 나눠 진행

## D-4주 · 자료 완성
- [ ] 노트북 작성 (STYLE_GUIDE 준수)
- [ ] 이론은 셀마다 내용 블록(`sv.block`) 하나로, 실습 · 코드 설명은 마크다운으로. 노트북 안에 슬라이드 없음 (STYLE_GUIDE 2절). 편 전체에 움직이는 그림 3개 이상
- [ ] 블록마다 `note=`에 강의할 때 할 말
- [ ] `uv run scripts/colab_format.py episodes/NN-name`으로 제목 셀 분리·물결표 띄어쓰기·그림 셀 감춤 정리
- [ ] 첫 셀이 `sv.title_card` 표지이고 `SV_VERSION`이 지금 suanviz 버전인지 확인
- [ ] `uv run scripts/render_review.py episodes/NN-name/notebook.ipynb`로 검토본을 만들어 그림·글자 잘림 확인
- [ ] 노트북 처음부터 끝까지 실행 확인 (Colab, 로컬 둘 다)
- [ ] 실습 프로젝트 코드 `project/`에 정리, 테스트 통과
- [ ] 슬라이드: `uv run scripts/make_slides.py episodes/NN-name --pdf`로 HTML 덱을 만들고 브라우저에서 처음부터 끝까지 넘겨 보기 (→로 그림 단계까지 넘어가는지, N으로 발표자 노트, H로 녹화용 화면)
- [ ] 오프닝 60초 대본, 챕터 전환 멘트
- [ ] 챕터 끝이나 정리에 `sv.quiz` 퀴즈 3 ~ 5문제
- [ ] 연습문제는 넣지 않음 (「## 연습문제」 칸 없음)
- [ ] 최신 정보 확인 (버전, 모델, 수치에 기준 날짜 표기)

## D-3주 · 녹화
- [ ] 녹화 환경 점검 (해상도, 글꼴 크기, 마이크, 조명)
- [ ] 노트북 위쪽에서 `sv.config(scale=1.25, autoplay=False)` 실행 후 녹화 (그림을 → 키로 넘김)
- [ ] 녹화 완료, 원본 백업

## D-2주 · 편집
- [ ] 편집, 자막
- [ ] 챕터 시작 시각을 `times.txt`에 적고 `uv run scripts/youtube_meta.py episodes/NN-name --times times.txt`로 설명란 초안(`youtube.md`) 생성

## D-1주 · 공개 준비
- [ ] 제목 3안 중 선택, 썸네일 2안 (`scripts/make_thumbnail.py` A안·B안, A/B 테스트)
- [ ] 설명란 (요약, 챕터, 노트북·GitHub 링크, 이전·다음 편)
- [ ] 태그, 재생목록(전체 + 단계별)
- [ ] 고정 댓글 (실습 노트북 링크, 질문 안내)
- [ ] 쇼츠 3 ~ 5개 제작 (`scripts/record_visual.py --shorts`로 그림 영상, `make_thumbnail.py --shorts`로 표지), 각 쇼츠에 이 편을 관련 동영상으로 연결
- [ ] 업로드 예약 (화요일)
- [ ] GitHub에 노트북·슬라이드 PDF 공개

## D+7일 · 점검
- [ ] 클릭률, 평균 시청 시간, 구독 전환 확인
- [ ] 클릭률 3% 미만이면 제목·썸네일 교체
- [ ] 댓글 질문을 정리해 노트북 FAQ나 다음 편에 반영
