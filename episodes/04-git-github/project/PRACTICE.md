# 실습: 가계부를 GitHub에 공개하고 PR로 기능 더하기

#04 Git·GitHub 한번에 끝내기의 실습 순서입니다. 내 컴퓨터의 터미널(#02)에서 따라 합니다.

## 준비 (처음 한 번)
1. [github.com](https://github.com)에서 계정을 만듭니다.
2. Git과 GitHub CLI(gh)를 설치합니다.
   - Windows: `winget install Git.Git` · `winget install GitHub.cli`
   - macOS: `xcode-select --install` · `brew install gh`
   - Linux(Ubuntu): `sudo apt install git gh`
3. 내 정보를 설정하고 로그인합니다.
   ```bash
   git config --global user.name "내 이름"
   git config --global user.email "GitHub 가입 이메일"
   git config --global init.defaultBranch main
   gh auth login
   ```

## 1. 공개하기
```bash
cd my-ledger                     # 이 폴더의 my-ledger를 복사해 와도 됩니다
git init
git add .
git commit -m "가계부 첫 버전"
gh repo create my-ledger --public --source=. --push
```
github.com/내아이디/my-ledger에서 README가 보이면 성공입니다.

## 2. 이슈 → 브랜치 → PR → 병합
```bash
gh issue create --title "월별 합계 보기"          # 이슈 #1
git switch -c monthly
# main.py에 기능을 더하고 실행해 봅니다
git commit -am "월별 합계 추가 (Fixes #1)"
git push -u origin monthly
gh pr create --fill                             # 웹의 Compare & pull request 버튼과 같음
gh pr merge --merge                             # 리뷰가 끝나면 병합
git switch main
git pull
git branch -d monthly
```

## 체크리스트
- [ ] 저장소 첫 화면에 README가 보인다 (`.env`는 올라가지 않았다)
- [ ] Issues 탭에 닫힌 이슈 #1이 있다
- [ ] Pull requests 탭에 병합된 PR이 있다
- [ ] Insights → Network에서 갈래와 병합 그래프가 보인다

## 한 걸음 더
- 친구와 서로의 저장소에 PR을 하나씩 보내 봅니다. 권한이 없다면 Fork → PR로 보냅니다.
- 아이디와 같은 이름의 저장소를 만들어 프로필 README를 꾸미고, my-ledger를 고정(Pin)합니다.

ⓒ 2027 [SuanLab](https://suanlab.com) · [이수안컴퓨터연구소](https://www.youtube.com/@suanlab) | All Rights Reserved
