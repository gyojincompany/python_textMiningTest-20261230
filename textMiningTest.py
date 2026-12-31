# 카운트기반 벡터화 모듈
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

# 영화 리뷰 데이터
reviews = [
    "정말 재미있는 영화다",
    "배우 연기가 훌륭하다",
    "스토리가 너무 좋다",
    "정말 지루한 영화다",
    "배우 연기가 형편없다",
    "스토리가 너무 재미없다",
    "배우 연기가 정말 좋다",
    "스토리가 지루하다",
    "정말 형편없는 영화다"
]

# 리뷰에서 단어 사전 생성->단어들만 추출
# 재미있는, 훌륭하다, 좋다, 지루한, 형편없다, 재미없다
# 1        2        3     4      5        6
# "배우 연기가 훌륭하다"->[0,1,0,0,0,0]
# "정말 재미있는 영화다"->[1,0,0,0,0,0]
# "정말 재미있는 영화고 두번봤는데 재미있는 영화다"->[2,0,0,0,0,0]


# 긍정:1, 부정:0 label
labels = [1, 1, 1, 0, 0, 0, 1, 0, 0]

# 텍스트를 벡터화(숫자화)

# 텍스트를 벡터화 해주는 객체 생성
vectorizer = CountVectorizer()

# 영화 리뷰 텍스트->벡터화(숫자화)
X = vectorizer.fit_transform(reviews)

print(X) # 결과인 X가 로지스틱회귀모델에 입력할 벡터 데이터

# 로지스틱 회귀모델 생성
model = LogisticRegression()

# 모델 학습
model.fit(X, labels)

# 새로운 리뷰 작성
new_reviews = ["정말 지루하고 재미없는 영화다"]

# 새로운 리뷰를 벡터화
new_X = vectorizer.transform(new_reviews)

# 모델 예측 결과 저장
predict = model.predict(new_X)

print(predict)

# 확률 출력
print(model.predict_proba(new_X))





