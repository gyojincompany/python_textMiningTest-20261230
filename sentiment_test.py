import re
import joblib
from konlpy.tag import Okt
from sklearn.feature_extraction.text import TfidfVectorizer # TF-IDF 기반 벡터화 모듈

# Okt 객체 생성
okt = Okt() # 형태소 분석 모듈

# text에서 형태소를 분석해서 형태소 단위로 토큰화를 수행하는 함수
def okt_tokenizer(text):
    tokens = okt.morphs(text)
    return tokens

# tfidf = TfidfVectorizer(
#     tokenizer=okt_tokenizer, # 토큰 생성기를 우리가 만든 함수로 지정
#     ngram_range=(1, 2), # 토큰의 단어 크기 1~2개의 단어로 지정
#     min_df=3, max_df=0.9 # 토큰의 출현 빈도가 최소 3번이상 최대 90% 이하인 것만 사용
# )

# 저장된 TF-IDF 벡터 학습 모델 불러오기
tfidf = joblib.load("backup/tfidf_train.pkl")

# 저장된 최적화된 로지스틱 회귀모델 불러오기
best_model = joblib.load("backup/SA_lr_best_model.pkl")

# TF-IDF 학습 여부 확인
print("학습 여부:", hasattr(tfidf, "vocabulary_"))

# 학습된 단어 개수 확인
print("단어 개수:", len(tfidf.vocabulary_))

str = input("감성 분석을 할 문장을 입력해주세요:")
str = re.compile(r"[ㄱ-ㅎ|가-힣]+").findall(str) # 한글이 아닌 문자 제거 후 재저장
str = [" ".join(str)]

str_tfidf = tfidf.transform(str) # 입력된 텍스트를 벡터화

# 감성 분석 모델에 입력->1 or 0으로 출력
str_predict = best_model.predict(str_tfidf)

if(str_predict == 0):
    print(f"당신이 입력한 {str} 문장은 부정적인 의미이시군요.")
else:
    print(f"당신이 입력한 {str} 문장은 긍적적인 의미이시군요.")