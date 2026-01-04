# 语音助手核心开发任务实现方案（含技术栈详解）
## 一、核心开发任务拆解与实现路径
### （一）MS 1：ASR与TTS核心功能实现（截止11.14.2025）
#### 1. 任务目标
完成英文语音→文本（ASR）、文本→英文语音（TTS）的本地化闭环转换，确保无网络依赖下的基础可用性。

#### 2. 技术栈选型
| 模块 | 核心技术/工具 | 选型理由 |
|------|---------------|----------|
| ASR（语音识别） | OpenAI Whisper（base.en模型） | 开源免费、本地化部署支持强，base.en轻量版兼顾速度与英文识别准确率（实测单词准确率≥95%），无需GPU也可流畅运行 |
| TTS（语音合成） | Coqui TTS（tts_models/en/ljspeech/tacotron2-DDC_ph模型） | 开源本地化，支持英文自然语音生成，模型体积小（约数百MB），支持自定义语速、语调，适配对话场景 |
| 音频处理 | FFmpeg + soundfile | 处理音频格式转换（如wav/mp3）、降噪预处理，Whisper和Coqui TTS的依赖工具 |
| 开发语言/框架 | Python 3.9+ | 适配所有选型工具的生态，代码易维护、团队协作成本低 |

#### 3. 具体实现步骤
##### （1）环境搭建与依赖安装
```bash
# 安装系统依赖（FFmpeg用于音频处理）
sudo apt update && sudo apt install ffmpeg  # Ubuntu/Debian
# 或 brew install ffmpeg  # macOS

# 安装Python依赖
pip install openai-whisper coqui-tts soundfile numpy
```

##### （2）ASR功能实现（语音→文本）
```python
import whisper

# 加载轻量英文模型（首次运行自动下载，约1.1GB）
asr_model = whisper.load_model("base.en")

def speech_to_text(audio_path):
    # 音频预处理：Whisper自动支持16kHz采样率转换，无需额外处理
    result = asr_model.transcribe(audio_path, language="en")  # 指定英文，提高准确率
    return result["text"]

# 测试：输入wav格式音频文件，输出文本
text = speech_to_text("user_query.wav")
print("识别结果：", text)
```

##### （3）TTS功能实现（文本→语音）
```python
from TTS.api import TTS

# 加载英文TTS模型（首次运行自动下载，约数百MB）
tts = TTS(model_name="tts_models/en/ljspeech/tacotron2-DDC_ph", gpu=False)  # 本地CPU运行

def text_to_speech(text, output_audio_path="system_response.wav"):
    # 生成语音并保存为wav文件
    tts.tts_to_file(text=text, file_path=output_audio_path)
    return output_audio_path

# 测试：输入文本，输出语音文件
audio_path = text_to_speech("The weather in Marburg today is few clouds with a minimum temperature of 7 degrees.")
```

##### （4）功能验证
- 测试用例：录制3-5条英文语音（含天气查询、日历操作指令），验证ASR识别准确率≥90%，TTS语音清晰可懂。
- 优化点：对嘈杂环境音频添加降噪预处理（使用`noisereduce`库），提升ASR识别稳定性。

### （二）MS 2：API交互功能实现（截止11.28.2025）
#### 1. 任务目标
封装天气API和日历API的调用逻辑，实现请求构造、响应解析、异常处理，确保本地化代码可正确与指定API交互。

#### 2. 技术栈选型
| 模块 | 核心技术/工具 | 选型理由 |
|------|---------------|----------|
| HTTP请求 | requests库 | Python开源主流HTTP工具，轻量易用，支持POST/PUT/DELETE等所有请求方法 |
| 数据解析 | json库（Python内置） | 原生支持JSON格式转换，无需额外依赖，适配API请求体/响应体格式 |
| 异常处理 | requests.exceptions + 自定义异常 | 捕获网络超时、API返回错误码等场景，确保系统鲁棒性 |
| 数据验证 | pydantic | 轻量数据校验库，验证API请求参数完整性（如日历创建需必填字段） |

#### 3. 具体实现步骤
##### （1）天气API交互实现
```python
import requests
import json
from pydantic import BaseModel, ValidationError

# 天气API请求参数模型（数据验证）
class WeatherRequest(BaseModel):
    place: str  # 必传参数：地点

WEATHER_API_URL = "https://api.responsible-nlp.net/weather.php"

def get_weather(place):
    try:
        # 验证请求参数
        WeatherRequest(place=place)
        # 构造POST请求（按API要求格式）
        response = requests.post(WEATHER_API_URL, data={"place": place}, timeout=10)
        response.raise_for_status()  # 抛出HTTP错误（如404、500）
        weather_data = response.json()
        # 解析响应：提取未来7天预报（结构化处理）
        parsed_forecast = []
        for day in weather_data.get("forecast", []):
            parsed_forecast.append({
                "day": day.get("day"),
                "min_temp": day["temperature"]["min"],
                "max_temp": day["temperature"]["max"],
                "condition": day.get("weather")
            })
        return {"place": weather_data.get("place"), "forecast": parsed_forecast}
    except ValidationError as e:
        return {"error": f"参数错误：{str(e)}"}
    except requests.exceptions.RequestException as e:
        return {"error": f"API请求失败：{str(e)}"}

# 测试：查询马尔堡天气
weather_result = get_weather("Marburg")
print(json.dumps(weather_result, indent=2))
```

##### （2）日历API交互实现（CRUD全操作）
```python
import requests
import json
from pydantic import BaseModel, ValidationError

CALENDAR_API_URL = "https://api.responsible-nlp.net/calendar.php"

# 日历创建请求体模型（必填字段校验）
class CalendarCreateRequest(BaseModel):
    title: str
    description: str
    start_time: str  # 格式：YYYY-MM-DDTHH:MM
    end_time: str
    location: str

# 1. 创建预约（POST）
def create_calendar_event(event_data):
    try:
        # 验证请求数据
        validated_data = CalendarCreateRequest(**event_data).dict()
        # 构造POST请求（JSON格式）
        response = requests.post(
            CALENDAR_API_URL,
            headers={"Content-Type": "application/json"},
            data=json.dumps(validated_data),
            timeout=10
        )
        response.raise_for_status()
        return {"success": True, "event_id": response.json().get("id")}  # 假设API返回事件ID
    except ValidationError as e:
        return {"error": f"参数错误：{str(e)}"}
    except requests.exceptions.RequestException as e:
        return {"error": f"创建失败：{str(e)}"}

# 2. 查询所有预约（GET）
def get_all_calendar_events():
    try:
        response = requests.get(CALENDAR_API_URL, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        return {"error": f"查询失败：{str(e)}"}

# 3. 查询单个预约（GET by ID）
def get_calendar_event(event_id):
    try:
        response = requests.get(f"{CALENDAR_API_URL}?id={event_id}", timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        return {"error": f"查询失败：{str(e)}"}

# 4. 更新预约（PUT）
def update_calendar_event(event_id, update_data):
    try:
        response = requests.put(
            f"{CALENDAR_API_URL}?id={event_id}",
            headers={"Content-Type": "application/json"},
            data=json.dumps(update_data),
            timeout=10
        )
        response.raise_for_status()
        return {"success": True}
    except requests.exceptions.RequestException as e:
        return {"error": f"更新失败：{str(e)}"}

# 5. 删除预约（DELETE）
def delete_calendar_event(event_id):
    try:
        response = requests.delete(f"{CALENDAR_API_URL}?id={event_id}", timeout=10)
        response.raise_for_status()
        return {"success": True}
    except requests.exceptions.RequestException as e:
        return {"error": f"删除失败：{str(e)}"}

# 测试：创建预约
test_event = {
    "title": "Meeting with team",
    "description": "Discuss project",
    "start_time": "2025-11-03T09:00",
    "end_time": "2025-11-03T10:00",
    "location": "Room 12"
}
create_result = create_calendar_event(test_event)
print(create_result)
```

##### （3）功能验证
- 测试用例：分别调用天气API（不同地点）、日历API的CRUD操作，验证响应解析正确，异常场景（如无效ID、缺失参数）能返回明确错误信息。
- 合规性检查：确保代码仅调用指定API，无其他外部资源请求。

### （三）MS 3：语音助手集成实现（截止12.12.2025）
#### 1. 任务目标
集成ASR/TTS、NLP处理、API交互模块，实现端到端语音交互，支持对话历史管理和上下文引用。

#### 2. 技术栈选型
| 模块 | 核心技术/工具 | 选型理由 |
|------|---------------|----------|
| 意图识别 | 规则匹配 + scikit-learn（朴素贝叶斯模型） | 规则匹配适配必支持指令，轻量机器学习模型提升泛化能力，本地训练推理无压力 |
| 实体提取 | spaCy（en_core_web_sm模型） + 正则表达式 | spaCy轻量英文NER模型（约100MB），支持地点、日期实体提取；正则匹配日期格式（如12th of January）、ID |
| 对话历史管理 | SQLite + SQLAlchemy（ORM） | 本地轻量数据库，存储对话历史；SQLAlchemy简化数据库操作，支持结构化查询 |
| 上下文解析 | 自定义指代映射逻辑 | 基于对话历史缓存关键实体（如最近地点、最近预约ID），实现“那里”“刚才创建的”等指代解析 |

#### 3. 具体实现步骤
##### （1）对话历史存储设计
```python
from sqlalchemy import create_engine, Column, Integer, String, JSON, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import datetime

# 初始化本地SQLite数据库（文件存储，无需服务）
engine = create_engine("sqlite:///conversation_history.db")
Base = declarative_base()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# 对话历史表结构
class ConversationTurn(Base):
    __tablename__ = "conversation_turns"
    id = Column(Integer, primary_key=True, index=True)
    user_speech = Column(String)  # 用户语音识别后的文本
    user_intent = Column(String)  # 意图（weather_query/calendar_create等）
    extracted_entities = Column(JSON)  # 提取的实体（地点、日期、预约信息等）
    system_response = Column(String)  # 系统响应文本
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

# 创建表
Base.metadata.create_all(bind=engine)

# 工具函数：添加对话历史
def add_conversation_turn(db, user_speech, user_intent, extracted_entities, system_response):
    db_turn = ConversationTurn(
        user_speech=user_speech,
        user_intent=user_intent,
        extracted_entities=extracted_entities,
        system_response=system_response
    )
    db.add(db_turn)
    db.commit()
    db.refresh(db_turn)
    return db_turn

# 工具函数：获取最近对话历史
def get_latest_conversation_turn(db, limit=1):
    return db.query(ConversationTurn).order_by(ConversationTurn.timestamp.desc()).limit(limit).first()
```

##### （2）NLP处理模块实现（意图识别+实体提取）
```python
import spacy
import re
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
import json

# 加载spaCy轻量英文模型（首次运行自动下载，约100MB）
nlp = spacy.load("en_core_web_sm")

# 1. 意图识别模型训练（基于少量样本）
# 训练数据：（用户指令文本，意图标签）
intent_training_data = [
    ("What will the weather be like today in Marburg?", "weather_query"),
    ("Will it rain there on Saturday?", "weather_query"),
    ("Add an appointment titled XYZ for the 12th of January.", "calendar_create"),
    ("Delete the previously created appointment.", "calendar_delete"),
    ("Where is my next appointment?", "calendar_query"),
    ("Change the place for my appointment tomorrow.", "calendar_update")
]

# 训练轻量朴素贝叶斯模型（本地训练，耗时<1秒）
texts, labels = zip(*intent_training_data)
intent_model = make_pipeline(TfidfVectorizer(), MultinomialNB())
intent_model.fit(texts, labels)

def recognize_intent(text):
    # 预测意图
    intent = intent_model.predict([text])[0]
    return intent

# 2. 实体提取函数
def extract_entities(text, intent, db):
    doc = nlp(text)
    entities = {}
    
    # 提取地点实体（天气查询、日历预约地点）
    locations = [ent.text for ent in doc.ents if ent.label_ == "GPE"]  # GPE：地理实体（城市、国家）
    if locations:
        entities["place"] = locations[0]
    else:
        # 上下文引用：如果用户说“那里”，取上一轮的地点
        latest_turn = get_latest_conversation_turn(db)
        if latest_turn and "place" in latest_turn.extracted_entities:
            entities["place"] = latest_turn.extracted_entities["place"]
    
    # 提取日期实体（支持自然语言日期和格式日期）
    date_pattern = r"(today|tomorrow|yesterday|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|\d{1,2}(th|st|nd|rd)\s+of\s+\w+)"
    date_matches = re.findall(date_pattern, text, re.IGNORECASE)
    if date_matches:
        entities["date"] = date_matches[0][0].lower()  # 取第一个匹配的日期
    
    # 提取日历预约实体（标题、地点、时间）
    if intent.startswith("calendar"):
        # 提取标题（titled后内容）
        title_match = re.search(r"titled\s+(\w+)", text, re.IGNORECASE)
        if title_match:
            entities["title"] = title_match.group(1)
        # 提取预约ID（上下文引用：“刚才创建的”→上一轮创建的ID）
        if "previously created" in text or "刚才" in text:
            latest_turn = get_latest_conversation_turn(db)
            if latest_turn and "event_id" in latest_turn.extracted_entities:
                entities["event_id"] = latest_turn.extracted_entities["event_id"]
    
    return entities
```

##### （3）业务逻辑集成（端到端流程）
```python
# 初始化数据库会话
db = SessionLocal()

def voice_assistant_pipeline(audio_input_path):
    # 1. ASR：语音→文本
    user_text = speech_to_text(audio_input_path)
    print(f"用户指令：{user_text}")
    
    # 2. NLP：意图识别+实体提取
    intent = recognize_intent(user_text)
    entities = extract_entities(user_text, intent, db)
    print(f"识别意图：{intent}，提取实体：{entities}")
    
    # 3. 业务逻辑处理+API调用
    system_response_text = ""
    if intent == "weather_query":
        if "place" not in entities:
            system_response_text = "Could you please specify the place for the weather query?"
        else:
            weather_data = get_weather(entities["place"])
            if "error" in weather_data:
                system_response_text = f"Sorry, {weather_data['error']}"
            else:
                # 生成天气响应文本（按用户查询日期筛选）
                target_date = entities.get("date", "today")
                for day in weather_data["forecast"]:
                    if day["day"] == target_date.lower() or (target_date == "today" and day["day"] == datetime.datetime.now().strftime("%A").lower()):
                        system_response_text = f"The weather in {weather_data['place']} on {day['day']} is {day['condition']}, with a minimum temperature of {day['min_temp']} degrees and a maximum of {day['max_temp']} degrees."
                        break
                if not system_response_text:
                    system_response_text = f"Sorry, no weather forecast found for {target_date} in {weather_data['place']}."
    
    elif intent == "calendar_create":
        # 构造日历创建数据（简化版，实际可通过用户补充缺失字段）
        event_data = {
            "title": entities.get("title", "Untitled Event"),
            "description": "Created via voice assistant",
            "start_time": entities.get("start_time", "2025-12-01T10:00"),
            "end_time": entities.get("end_time", "2025-12-01T11:00"),
            "location": entities.get("place", "Default Location")
        }
        create_result = create_calendar_event(event_data)
        if "success" in create_result:
            system_response_text = f"Appointment created successfully with ID {create_result['event_id']}."
            # 存储事件ID到实体，供后续上下文引用
            entities["event_id"] = create_result["event_id"]
        else:
            system_response_text = f"Sorry, failed to create appointment: {create_result['error']}"
    
    # 其他意图（calendar_query/calendar_update/calendar_delete）类似实现...
    
    # 4. 保存对话历史
    add_conversation_turn(
        db=db,
        user_speech=user_text,
        user_intent=intent,
        extracted_entities=entities,
        system_response=system_response_text
    )
    
    # 5. TTS：文本→语音
    audio_output_path = text_to_speech(system_response_text)
    print(f"系统响应：{system_response_text}")
    return audio_output_path

# 测试端到端流程
output_audio = voice_assistant_pipeline("user_query.wav")
```

##### （4）功能验证
- 测试用例：覆盖所有必支持指令（如“Will it rain there on Saturday?”需关联上一轮地点），验证端到端流程通顺，上下文引用准确。
- 优化点：补充实体缺失时的用户引导（如未指定地点时，TTS询问“请告诉我查询的地点”）。

### （四）MS 4：Docker容器化与评估报告（截止01.30.2025）
#### 1. 任务目标
将语音助手打包为Docker容器，确保跨环境可运行；编写评估报告，完成最终交付。

#### 2. 技术栈选型
| 模块 | 核心技术/工具 | 选型理由 |
|------|---------------|----------|
| 容器化 | Docker + Dockerfile | 开源主流容器化工具，支持环境打包，确保一致性运行 |
| 报告编写 | LaTeX / Markdown（转换为PDF） | 满足DIN A4格式要求，LaTeX排版规范，Markdown简洁高效 |
| 性能测试 | time库（Python内置） + 人工评分表 | 测试响应延迟；人工评估功能完整性、用户体验 |

#### 3. 具体实现步骤
##### （1）Docker容器化实现
###### ① 编写Dockerfile
```dockerfile
# 基础镜像：Python 3.9轻量版
FROM python:3.9-slim

# 设置工作目录
WORKDIR /app

# 安装系统依赖（FFmpeg、gcc用于编译部分Python依赖）
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# 复制项目文件
COPY . /app

# 安装Python依赖
RUN pip install --no-cache-dir -r requirements.txt

# 下载预训练模型（避免容器运行时下载，节省时间）
RUN python -c "import whisper; whisper.load_model('base.en')" && \
    python -c "from TTS.api import TTS; TTS(model_name='tts_models/en/ljspeech/tacotron2-DDC_ph', gpu=False)" && \
    python -c "import spacy; spacy.load('en_core_web_sm')"

# 暴露音频输入输出目录（可选，用于外部挂载）
VOLUME ["/app/audio"]

# 容器启动命令（运行语音助手服务，示例：等待输入音频文件并处理）
CMD ["python", "assistant_main.py"]
```

###### ② 编写requirements.txt
```txt
openai-whisper==20231106
coqui-tts==0.13.3
requests==2.31.0
pydantic==2.5.2
spacy==3.7.2
scikit-learn==1.3.2
sqlalchemy==2.0.23
numpy==1.26.2
soundfile==0.12.1
noisereduce==3.0.0
```

###### ③ 构建与测试Docker镜像
```bash
# 构建镜像
docker build -t voice-assistant:v1 .

# 运行容器（挂载本地音频目录，用于输入输出）
docker run -v $(pwd)/audio:/app/audio voice-assistant:v1
```

##### （2）评估报告编写
- 结构：封面页（团队成员姓名+学籍号）+ 正文（2页A4）
- 正文内容：
  1. 系统概述：简要介绍架构与核心功能
  2. 评估方法：功能测试（指令成功率）、准确性测试（ASR/NLP准确率）、性能测试（响应延迟）
  3. 测试结果：量化数据（如指令成功率92%、ASR准确率95%、平均响应延迟3秒）
  4. 总结：系统优缺点与改进方向

## 二、技术栈汇总表
| 功能模块 | 核心技术/工具 | 核心作用 |
|----------|---------------|----------|
| 语音识别（ASR） | OpenAI Whisper（base.en） | 英文语音→文本转换 |
| 语音合成（TTS） | Coqui TTS（英文模型） | 文本→英文语音转换 |
| HTTP请求 | requests | 与天气/日历API交互 |
| 数据验证 | pydantic | 校验API请求参数 |
| 意图识别 | 规则匹配 + scikit-learn（朴素贝叶斯） | 识别用户指令意图（天气/日历操作） |
| 实体提取 | spaCy（en_core_web_sm） + 正则表达式 | 提取地点、日期、预约信息等实体 |
| 对话历史存储 | SQLite + SQLAlchemy | 本地存储对话历史，支持上下文引用 |
| 容器化 | Docker + Dockerfile | 打包系统环境与依赖，确保可移植性 |
| 开发语言 | Python 3.9+ | 所有模块的开发与集成 |

## 三、关键注意事项
1. 本地化合规：所有模型（Whisper、Coqui TTS、spaCy）均需下载到本地，容器运行时禁止联网下载，确保无云依赖。
2. 性能优化：优先选用轻量模型，避免复杂计算，确保CPU环境下响应延迟≤5秒。
3. 兼容性：Docker镜像基于Python 3.9-slim，适配Linux/macOS/Windows等主流系统。
4. 测试覆盖：每个里程碑完成后，需覆盖正向用例、异常用例（如缺失参数、无效输入），确保功能稳定性。