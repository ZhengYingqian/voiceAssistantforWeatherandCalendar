import whisper
from TTS.api import TTS
import requests
import json
from pydantic import BaseModel, ValidationError
from sqlalchemy import create_engine, Column, Integer, String, JSON, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import datetime
import spacy
import re
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline

# --------------------------
# 1. ASR模块 - 语音识别
# --------------------------
print("Loading ASR model (Whisper base.en)...")
asr_model = whisper.load_model("base.en")

def speech_to_text(audio_path):
    """将语音文件转换为文本"""
    # 音频预处理：Whisper自动支持16kHz采样率转换，无需额外处理
    result = asr_model.transcribe(audio_path, language="en")  # 指定英文，提高准确率
    return result["text"]

# --------------------------
# 2. TTS模块 - 语音合成
# --------------------------
print("Loading TTS model...")
tts = TTS(model_name="tts_models/en/ljspeech/tacotron2-DDC_ph", gpu=False)  # 本地CPU运行

def text_to_speech(text, output_audio_path="system_response.wav"):
    """将文本转换为语音文件"""
    tts.tts_to_file(text=text, file_path=output_audio_path)
    return output_audio_path

# --------------------------
# 3. API交互模块 - 天气API
# --------------------------
# 天气API请求参数模型（数据验证）
class WeatherRequest(BaseModel):
    place: str  # 必传参数：地点

WEATHER_API_URL = "https://api.responsible-nlp.net/weather.php"

def get_weather(place):
    """调用天气API获取指定地点的天气信息"""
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

# --------------------------
# 4. API交互模块 - 日历API
# --------------------------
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
    """创建日历预约"""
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
    """获取所有日历预约"""
    try:
        response = requests.get(CALENDAR_API_URL, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        return {"error": f"查询失败：{str(e)}"}

# 3. 查询单个预约（GET by ID）
def get_calendar_event(event_id):
    """根据ID查询单个日历预约"""
    try:
        response = requests.get(f"{CALENDAR_API_URL}?id={event_id}", timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        return {"error": f"查询失败：{str(e)}"}

# 4. 更新预约（PUT）
def update_calendar_event(event_id, update_data):
    """更新日历预约"""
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
    """删除日历预约"""
    try:
        response = requests.delete(f"{CALENDAR_API_URL}?id={event_id}", timeout=10)
        response.raise_for_status()
        return {"success": True}
    except requests.exceptions.RequestException as e:
        return {"error": f"删除失败：{str(e)}"}

# --------------------------
# 5. 对话历史管理模块
# --------------------------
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
    """添加对话历史记录"""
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
    """获取最近的对话历史记录"""
    return db.query(ConversationTurn).order_by(ConversationTurn.timestamp.desc()).limit(limit).first()

# --------------------------
# 6. NLP处理模块 - 意图识别和实体提取
# --------------------------
print("Loading NLP models...")
# 加载spaCy轻量英文模型（首次运行自动下载，约100MB）
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Downloading spaCy English model...")
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"], check=True)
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
    """识别用户意图"""
    # 预测意图
    intent = intent_model.predict([text])[0]
    return intent

# 2. 实体提取函数
def extract_entities(text, intent, db):
    """提取文本中的实体"""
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

# --------------------------
# 7. 主程序 - 语音助手端到端流程
# --------------------------
def voice_assistant_pipeline(audio_input_path):
    """语音助手端到端处理流程"""
    # 初始化数据库会话
    db = SessionLocal()
    
    try:
        # 1. ASR：语音→文本
        print(f"\nStep 1: Converting speech to text from {audio_input_path}...")
        user_text = speech_to_text(audio_input_path)
        print(f"User query: {user_text}")
        
        # 2. NLP：意图识别+实体提取
        print("\nStep 2: Analyzing user intent and extracting entities...")
        intent = recognize_intent(user_text)
        entities = extract_entities(user_text, intent, db)
        print(f"Recognized intent: {intent}")
        print(f"Extracted entities: {entities}")
        
        # 3. 业务逻辑处理+API调用
        print("\nStep 3: Processing request and calling APIs...")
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
        
        elif intent == "calendar_query":
            if "event_id" in entities:
                event = get_calendar_event(entities["event_id"])
                if "error" in event:
                    system_response_text = f"Sorry, {event['error']}"
                else:
                    system_response_text = f"Your appointment: {event.get('title', 'No title')} at {event.get('location', 'No location')} from {event.get('start_time', 'No start time')} to {event.get('end_time', 'No end time')}."
            else:
                events = get_all_calendar_events()
                if "error" in events:
                    system_response_text = f"Sorry, {events['error']}"
                else:
                    if isinstance(events, list) and len(events) > 0:
                        system_response_text = f"You have {len(events)} appointments. The next one is: {events[0].get('title', 'No title')} at {events[0].get('location', 'No location')}."
                    else:
                        system_response_text = "You have no appointments."
        
        elif intent == "calendar_update":
            if "event_id" not in entities:
                system_response_text = "Could you please specify which appointment to update?"
            else:
                update_data = {}
                if "place" in entities:
                    update_data["location"] = entities["place"]
                if update_data:
                    update_result = update_calendar_event(entities["event_id"], update_data)
                    if "success" in update_result:
                        system_response_text = "Appointment updated successfully."
                    else:
                        system_response_text = f"Sorry, failed to update appointment: {update_result['error']}"
                else:
                    system_response_text = "Please specify what to update in the appointment."
        
        elif intent == "calendar_delete":
            if "event_id" not in entities:
                system_response_text = "Could you please specify which appointment to delete?"
            else:
                delete_result = delete_calendar_event(entities["event_id"])
                if "success" in delete_result:
                    system_response_text = "Appointment deleted successfully."
                else:
                    system_response_text = f"Sorry, failed to delete appointment: {delete_result['error']}"
        
        else:
            system_response_text = "Sorry, I don't understand that command yet."
        
        # 4. 保存对话历史
        print("\nStep 4: Saving conversation history...")
        add_conversation_turn(
            db=db,
            user_speech=user_text,
            user_intent=intent,
            extracted_entities=entities,
            system_response=system_response_text
        )
        
        # 5. TTS：文本→语音
        print("\nStep 5: Converting response to speech...")
        audio_output_path = text_to_speech(system_response_text)
        print(f"System response: {system_response_text}")
        print(f"Response saved to: {audio_output_path}")
        
        return audio_output_path
    
    finally:
        db.close()

# --------------------------
# 8. 测试函数
# --------------------------
def test_modules():
    """测试各个模块的功能"""
    print("Testing individual modules...")
    
    # 测试ASR（如果有测试音频文件）
    print("\n1. Testing ASR module...")
    try:
        test_text = speech_to_text("user_query.wav")
        print(f"ASR test result: {test_text}")
    except Exception as e:
        print(f"ASR test failed (no test audio file?): {e}")
    
    # 测试TTS
    print("\n2. Testing TTS module...")
    try:
        test_audio = text_to_speech("This is a test of the TTS system.")
        print(f"TTS test result: Audio saved to {test_audio}")
    except Exception as e:
        print(f"TTS test failed: {e}")
    
    # 测试意图识别
    print("\n3. Testing intent recognition...")
    test_queries = [
        "What's the weather like in Berlin?",
        "Add an appointment titled Meeting tomorrow.",
        "Delete the last appointment."
    ]
    for query in test_queries:
        intent = recognize_intent(query)
        print(f"Query: '{query}' -> Intent: {intent}")
    
    print("\nModule tests completed!")

# --------------------------
# 主程序入口
# --------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("Voice Assistant Initialization")
    print("=" * 60)
    
    # 初始化所有模型
    print("Initializing all models...")
    
    # 提供两种运行模式
    print("\nChoose an option:")
    print("1. Run end-to-end pipeline (requires input audio file)")
    print("2. Test individual modules")
    print("3. Exit")
    
    choice = input("Enter your choice (1/2/3): ").strip()
    
    if choice == "1":
        audio_file = input("Enter the path to your audio file: ").strip()
        if not audio_file:
            audio_file = "user_query.wav"  # 默认文件名
        try:
            output_audio = voice_assistant_pipeline(audio_file)
            print(f"\nPipeline completed! Response saved to: {output_audio}")
        except Exception as e:
            print(f"\nError in pipeline: {e}")
            import traceback
            traceback.print_exc()
    
    elif choice == "2":
        test_modules()
    
    elif choice == "3":
        print("Exiting...")
    
    else:
        print("Invalid choice. Exiting...")
    
    print("\n" + "=" * 60)
    print("Voice Assistant Session Ended")
    print("=" * 60)
