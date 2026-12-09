"""모델 B는 A와 같은 영화 정보에 대상 사용자의 이웃 반응 두 가지를 더한다.

neighbor_rated는 해당 영화를 평가한 이웃 수, neighbor_liked는 그중
4점 이상을 준 이웃 수다. 두 모델의 학습 설정과 채점 기준은 train.py에서 공유한다.
"""
from model_a import FEATURES as MOVIE_FEATURES

FEATURES = [*MOVIE_FEATURES, "neighbor_rated", "neighbor_liked"]
