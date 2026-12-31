import json
import pandas as pd
import joblib
from konlpy.tag import Okt
from sklearn.feature_extraction.text import TfidfVectorizer # TF-IDF 기반 벡터화 모듈
import matplotlib.pyplot as plt

# 준비된 뉴스 json 파일 불러오기
with open("data/코로나_naver_news.json", encoding="utf-8") as f:
    data = json.load(f)

# print(data)

# description(뉴스 요약), title(뉴스 제목) 열만 추출
data_title = [] # 타이틀이 저장될 빈 리스트
data_description = [] # 요약이 저장될 빈 리스트

for item in data:
    data_title.append(item["title"])
    data_description.append(item["description"])

print(data_title)
print(data_description)

# Okt 객체 생성
okt = Okt() # 형태소 분석 모듈

# text에서 형태소를 분석해서 형태소 단위로 토큰화를 수행하는 함수
def okt_tokenizer(text):
    tokens = okt.morphs(text)
    return tokens

# 추출한 2개의 제목, 요약 리스트를 DataFrame로 변환
data_df = pd.DataFrame({"title": data_title, "description": data_description})

print(data_df)

# 저장된 벡터 학습 모델 불러오기
tfidf = joblib.load("backup/tfidf_train.pkl")
# 뉴스의 제목을 벡터화
data_title_tfidf = tfidf.transform(data_df["title"])
#뉴스의 요약을 벡터화
data_description_tfidf = tfidf.transform(data_df["description"])

# 저장된 최적화된 로지스틱 회귀모델 불러오기
best_model = joblib.load("backup/SA_lr_best_model.pkl")

# 불러온 최적 감성분석 로지스틱 회귀모델에 뉴스의 제목과 요약을 입력
data_title_predict = best_model.predict(data_title_tfidf)
data_description_predict = best_model.predict(data_description_tfidf)

print(data_title_predict)
print(data_description_predict)

# 예측 결과(긍정 1, 부정 0)를 data_df 의 새로운 열로 생성
data_df["title_label"] = data_title_predict
data_df["description_label"] = data_description_predict

data_df.to_csv("data/코로나뉴스_감성분석.csv", encoding="utf-8", index=False)

# 긍정 부정별 뉴스의 갯수 출력
print(data_df["title_label"].value_counts())
print(data_df["description_label"].value_counts())

# 긍정 뉴스와 부정 뉴스 데이터를 분리 후 비교 분석

# 부정 감성 뉴스가 담길 빈 DataFrame
NEG_data_df = pd.DataFrame(columns=["title", "title_label","description","description_label"])
# 긍정 감성 뉴스가 담길 빈 DataFrame
POS_data_df = pd.DataFrame(columns=["title", "title_label","description","description_label"])

for index, data in data_df.iterrows(): # 1행씩 회전->1행이 data에 저장되고, index=0
    # iterrows() -> 판다스 프레임의 데이터를 한 행씩 읽어오는 함수
    title = data["title"] # 1회전->첫행의 title 값만 추출
    description = data["description"]
    title_label = data["title_label"]
    description_label = data["description_label"]

    if description_label == 0: # 요약이 부정인 뉴스만 추출
        NEG_data_df = pd.concat(
            [NEG_data_df,pd.DataFrame(
                [[title, title_label, description, description_label]],
                columns=["title", "title_label", "description", "description_label"]
            )],ignore_index=True
        )
    else:
        POS_data_df = pd.concat([
            POS_data_df, pd.DataFrame(
                [[title, title_label, description, description_label]],
                columns=["title", "title_label", "description", "description_label"]
            )],ignore_index=True
        )

print(NEG_data_df)
print(POS_data_df)

NEG_data_df.to_csv("data/부정_코로나뉴스.csv", encoding="utf-8", index=False)
POS_data_df.to_csv("data/긍정_코로나뉴스.csv", encoding="utf-8", index=False)

print("부정 뉴스의 개수:",len(NEG_data_df))
print("긍정 뉴스의 개수:",len(POS_data_df))

# 분석 결과 확인

# 긍정 뉴스에서 형태소 분석 : 명사 추출 -> 긍정 뉴스에 많이 쓰인 단어를 추출
POS_description = POS_data_df["description"] # 긍정 뉴스의 요약열만 추출

print(POS_description)

# 긍정 뉴스에서 명사만 추출한 리스트가 저장될 빈 리스트
POS_description_nouns = []

for descr in POS_description:
    POS_description_nouns.append(okt.nouns(descr))
    # 명사 형태소만 추출하여 빈 리스트에 추가

print(POS_description_nouns)

POS_description_nouns_join = []

for descr in POS_description_nouns:
    descr2 = [w for w in descr if len(w) > 1] # 길이가 1보다 큰 토큰만 추출
    POS_description_nouns_join.append(" ".join(descr2))
    # 토큰들을 연결해서 하나의 리스트로 생성

print(POS_description_nouns_join)

# 부정 뉴스에서 형태소 분석 : 명사 추출 -> 부정 뉴스에 많이 쓰인 단어를 추출
NEG_description = NEG_data_df["description"] # 긍정 뉴스의 요약열만 추출

# 부정 뉴스에서 명사만 추출한 리스트가 저장될 빈 리스트
NEG_description_nouns = []

for descr in NEG_description:
    NEG_description_nouns.append(okt.nouns(descr))
    # 명사 형태소만 추출하여 빈 리스트에 추가

print(NEG_description_nouns)

NEG_description_nouns_join = []

for descr in NEG_description_nouns:
    descr2 = [w for w in descr if len(w) > 1] # 길이가 1보다 큰 토큰만 추출
    NEG_description_nouns_join.append(" ".join(descr2))
    # 토큰들을 연결해서 하나의 리스트로 생성

print(NEG_description_nouns_join)

# 결과 시각화 하기

# 긍정 뉴스
# TF-IDF 기반 DTM 구성하기 -> 중요 단어를 판별하기 위함
POS_tfidf = TfidfVectorizer(tokenizer=okt_tokenizer, min_df=2)
# min_df=2 최소 2개의 문서에 등장한 단어만 사용

# 학습 및 DTM으로 만들기
POS_dtm = POS_tfidf.fit_transform(POS_description_nouns_join)
print(POS_dtm)

# 단어별 TF-IDF의 합계 구하기
POS_vocab = dict() # 단어와 TF_IDF 점수를 저장할 빈 딕셔너리 생성

for idx, word in enumerate(POS_tfidf.get_feature_names_out()):
    POS_vocab[word] = POS_dtm.getcol(idx).sum()

# print(POS_vocab)

POS_words = sorted(
    POS_vocab.items(),
    key=lambda x: x[1],
    reverse=True
)

print(POS_words)

# 부정 뉴스
# TF-IDF 기반 DTM 구성하기 -> 중요 단어를 판별하기 위함
NEG_tfidf = TfidfVectorizer(tokenizer=okt_tokenizer, min_df=2)
# min_df=2 최소 2개의 문서에 등장한 단어만 사용

# 학습 및 DTM으로 만들기
NEG_dtm = NEG_tfidf.fit_transform(NEG_description_nouns_join)
print(NEG_dtm)

# 단어별 TF-IDF의 합계 구하기
NEG_vocab = dict() # 단어와 TF_IDF 점수를 저장할 빈 딕셔너리 생성

for idx, word in enumerate(NEG_tfidf.get_feature_names_out()):
    NEG_vocab[word] = NEG_dtm.getcol(idx).sum()

# print(POS_vocab)

NEG_words = sorted(
    NEG_vocab.items(),
    key=lambda x: x[1],
    reverse=True
)
print("-------------- 부정 뉴스 단어 DTM -----------------")
print(NEG_words)

# DTM 기반 단어 사전의 상위 단어로 bar 차트 그리기

# 한글 깨짐 방지
plt.rcParams['font.family'] = "Malgun Gothic" # 맑은 고딕
plt.rcParams['axes.unicode_minus'] = False # 마이너스 기호 깨짐 방지

max = 15

# 긍정 뉴스의 상위 15개 단어 바 그래프
plt.bar(range(max), [i[1] for i in POS_words[:max]], color="blue")
plt.title(f"긍정 뉴스의 단어 상위 {max}개", fontsize=15)
plt.xlabel("단어", fontsize=12)
plt.ylabel("TF-IDF의 합", fontsize=12)
plt.xticks(range(max), [i[0] for i in POS_words[:max]], rotation=70)

plt.show()

# 부정 뉴스의 상위 15개 단어 바 그래프
plt.bar(range(max), [i[1] for i in NEG_words[:max]], color="blue")
plt.title(f"부정 뉴스의 단어 상위 {max}개", fontsize=15)
plt.xlabel("단어", fontsize=12)
plt.ylabel("TF-IDF의 합", fontsize=12)
plt.xticks(range(max), [i[0] for i in NEG_words[:max]], rotation=70)

plt.show()