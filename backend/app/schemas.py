from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DefectOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    defect_type: str
    confidence: float
    bbox: list[float]
    model_source: str


class ReviewIn(BaseModel):
    reviewer: str = Field(min_length=1, max_length=100)
    decision: Literal["CONFORME", "REJET"]
    comment: str = Field(default="", max_length=1000)


class ReviewOut(ReviewIn):
    model_config = ConfigDict(from_attributes=True)
    id: int
    reviewed_at: datetime


class InspectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    piece_id: str
    batch_id: str
    camera_id: str
    created_at: datetime
    auto_status: str
    final_status: str
    anomaly_score: float
    yolo_max_conf: float
    model_version: str
    latency_ms: float
    source: str
    defects: list[DefectOut] = []
    reviews: list[ReviewOut] = []


class ReportRequest(BaseModel):
    batch_id: str = Field(min_length=1, max_length=100)


class ReportOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    batch_id: str
    generated_at: datetime
    status: str
    total_inspected: int
    rejected_count: int
    review_count: int
    defect_rate: float
    llm_summary: str | None
    summary_source: str | None
    report_path: str | None
    error: str | None
