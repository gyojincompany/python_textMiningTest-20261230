import warnings
warnings.filterwarnings("ignore") # 경고 제거

import pandas as pd
import re # 정규식 모듈
from konlpy.tag import Okt # 형태소 분석 모듈

from sklearn.linear_model import LogisticRegression  # 로지스틱 회귀모델
from sklearn.feature_extraction.text import TfidfVectorizer # TF-IDF 기반 벡터화 모듈
from sklearn.model_selection import GridSearchCV # 최적의 하이퍼 매개변수를 구해주는 모듈
from sklearn.metrics import accuracy_score  # 정확도 계산 모듈

import joblib

# 모델 훈련용 데이터와 평가용 데이터 준비->구분기호를 tab으로 지정

# 훈련용 데이터를 불러와 데이터 프레임으로 저장
nsmc_train_df = pd.read_csv("data/ratings_train.txt",
    sep="\t", encoding="utf-8", engine="python")

print(nsmc_train_df.info())

# 결측치 제거
nsmc_train_df = nsmc_train_df[nsmc_train_df["document"].notnull()]
print(nsmc_train_df.info())

# 평가용 데이터를 불러와 데이터 프레임으로 저장
nsmc_test_df = pd.read_csv("data/ratings_test.txt",
    sep="\t", encoding="utf-8", engine="python")

print(nsmc_test_df.info())

# 결측치 제거
nsmc_test_df = nsmc_test_df[nsmc_test_df["document"].notnull()]
print(nsmc_test_df.info())

# 훈련용 데이터와 평가용 데이터의 label 열의 빈도수 조사(1,0이 각각 몇개 씩)
print(nsmc_train_df["label"].value_counts())
print(nsmc_test_df["label"].value_counts())

# document 내의 한글을 제외한 특수문자, 영어, 숫자 등은 제거(공백으로 변환)
nsmc_train_df["document"] = nsmc_train_df["document"].apply(lambda x: re.sub(r"[^ㄱ-ㅎ|가-힣]+", " ", x))
nsmc_test_df["document"] = nsmc_test_df["document"].apply(lambda x: re.sub(r"[^ㄱ-ㅎ|가-힣]+", " ", x))
# a-z|A-Z -> 영어를 제외한 나머지 문자 제거

print(nsmc_test_df)


# Okt 객체 생성
okt = Okt() # 형태소 분석 모듈

# text에서 형태소를 분석해서 형태소 단위로 토큰화를 수행하는 함수
def okt_tokenizer(text):
    tokens = okt.morphs(text)
    return tokens

# TF-IDF 기반 벡터화에 사용할 tfidf 객체 생성
tfidf = TfidfVectorizer(
    tokenizer=okt_tokenizer, # 토큰 생성기를 우리가 만든 함수로 지정
    ngram_range=(1, 2), # 토큰의 단어 크기 1~2개의 단어로 지정
    min_df=3, max_df=0.9 # 토큰의 출현 빈도가 최소 3번이상 최대 90% 이하인 것만 사용
)

# 벡터화
tfidf.fit(nsmc_train_df["document"])
nsmc_train_tfidf = tfidf.transform(nsmc_train_df["document"]) # 벡터화 변환 수행
print(nsmc_train_tfidf)

# 학습 데이터 텍스트를 벡터화한 데이터를 저장
joblib.dump(nsmc_train_tfidf, "backup/tfidf_train.pkl")

# LogisticRegression 모델 생성
SA_lr = LogisticRegression(random_state=0)
# 모델 학습->정답:label
SA_lr.fit(nsmc_train_tfidf, nsmc_train_df["label"])

# 최적화된 하이퍼 파라미터 찾기->최적 모델로 생성

# 최적화 모델을 찾기 위한 파라미터의 후보군
params = {"C":[1,3,3.5,4,4.5,5]} # 규제(Regularization)
# 0.001,0.001,0.1,1,10,100,1000
# 10->1,3,5,7,9,10,11,13,15
# 7->5,5.5,6,6.5,7,7.5,8,8.5

SA_lr_grid_cv = GridSearchCV(SA_lr, params, cv=3, scoring="accuracy", verbose=1)
# verbose->GridSearchCV의 실행과정을 간단한게 출력 0~3

# 최적화된 모델에 다시 학습
SA_lr_grid_cv.fit(nsmc_train_tfidf, nsmc_train_df["label"])

print(SA_lr_grid_cv.best_params_, SA_lr_grid_cv.best_score_)

SA_lr_best = SA_lr_grid_cv.best_estimator_ # 최적 파라미터로 찾은 best 모델 저장

# 만들어진 최적 모델을 저장
joblib.dump(SA_lr_best, "backup/SA_lr_best_model.pkl")

# 평가용 데이터를 tfidf 벡터로 변환
nsmc_test_tfidf = tfidf.transform(nsmc_test_df["document"])
# 평가용 데이터로 최적 모델의 예측 결과 저장
nsmc_test_predict = SA_lr_best.predict(nsmc_test_tfidf)

nsmc_accuracy = accuracy_score(nsmc_test_df["label"], nsmc_test_predict)
print("감성 분석 모델의 정확도:",nsmc_accuracy)












