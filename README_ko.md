# ISDWR-G — 초기 GitHub 등록 안내

기준 모델은 v2.6, 최신 실험 모델은 v2.7-R이다. 과거 버전은 실제 소스 스냅샷을 `history/`에 보존했다. 원본 Git 커밋 이력이 존재하지 않으므로 과거 커밋을 조작하여 생성하지 않는다.

1. GitHub Desktop에서 YoungJoo-Kwon/ISDWR-G를 Clone한다.
2. ZIP을 풀고 README.md가 있는 폴더의 **내용 전체**를 Clone 폴더로 복사한다. `.github`, `.gitignore`도 포함한다. 기존 `.git` 폴더는 삭제하지 않는다.
3. 변경 파일을 검토하고 `Initial import of ISDWR-G research snapshots` 메시지로 Commit to main을 수행한다.
4. Push origin을 수행한다. 원격 저장소에서 README와 파일을 확인한다.

공개 저장소이므로 업로드 전 저작권·개인정보·라이선스 검토를 권장한다. 이 패키지는 실제 개인의 정신건강 자료를 포함하도록 설계하지 않았으며 모델 결과는 합성 자료이다. 라이선스는 연구자가 결정할 때까지 지정하지 않는다.

이후 브랜치 `develop`, `feature/burnout-decoupling`, `feature/active-recovery`를 활용한다. 버전 태그는 해당 소스와 검증 범위를 확인한 뒤 생성한다. 초기 커밋에는 두 모델의 스냅샷이 공존하므로 과거 릴리스 태그를 같은 커밋에 일괄 부여하지 않는다.
