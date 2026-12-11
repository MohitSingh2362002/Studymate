import json
from pathlib import Path
from pydantic import ValidationError
from app.agent.models import Quiz, QuizQuestion


def main():
    sample_path = Path(__file__).with_name("sample_quiz.json")
    payload = json.loads(sample_path.read_text(encoding="utf-8"))

    # 1. Valid Quiz
    quiz = Quiz.model_validate(payload["valid_quiz"])
    print(f"[PASS] valid_quiz -> {len(quiz.questions)} question(s)")

    # 2. Bad cases (all should raise ValidationError)
    for case in payload["bad_cases"]:
        name = case["name"]
        model = Quiz if case.get("is_quiz") else QuizQuestion
        try:
            model.model_validate(case["data"])
            raise AssertionError(f"[FAIL] {name} unexpectedly passed validation!")
        except ValidationError as e:
            print(f"[PASS] {name} rejected ({e.error_count()} error(s))")


if __name__ == "__main__":
    main()
