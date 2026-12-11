from pydantic import BaseModel, Field


class QuizQuestion(BaseModel):
    question: str = Field(..., min_length=1)
    options: list[str] = Field(..., min_length=4, max_length=4)
    answer_index: int = Field(..., ge=0, le=3)
    explanation: str = Field(..., min_length=1)
    file: str = Field(..., min_length=1)
    page: int = Field(..., ge=1)
    topic: str = Field(..., min_length=1)


class Quiz(BaseModel):
    questions: list[QuizQuestion] = Field(..., min_length=1)
