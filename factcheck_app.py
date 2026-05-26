# factcheck_app.py
"""
ニュース文脈検証・ファクトチェック自動化アプリ
- 改善版 v2.0 -
"""

import json
import re
import hashlib
import time
import os
import logging
import sqlite3
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from urllib.parse import urlparse
from functools import lru_cache
from pathlib import Path

# 外部ライブラリ
import feedparser
import requests
from bs4 import BeautifulSoup
import google.generativeai as genai
from tavily import TavilyClient
import schedule
from dotenv import load_dotenv

# json-repair: 壊れたJSONを修復するライブラリ（オプション）
try:
    import json_repair
    HAS_JSON_REPAIR = True
except ImportError:
    HAS_JSON_REPAIR = False

# 環境変数の読み込み
load_dotenv()

# ==================== ロギング設定 ====================
def setup_logging():
    """ロギングの初期設定"""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        handlers=[
            logging.FileHandler(log_dir / f"factcheck_{datetime.now().strftime('%Y%m%d')}.log", encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

logger = setup_logging()


# ==================== 設定 ====================
class Config:
    """アプリケーション設定"""
    
    # API Keys
    NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    
    # 信頼できるニュースソース（RSS）
    TRUSTED_RSS_FEEDS = [
        "https://www3.nhk.or.jp/news/rss/news.xml",
        "https://feeds.bbci.co.uk/news/rss.xml",
        "https://rss.nytimes.com/services/xml/rss/nyt/World.xml",
    ]
    
    # 収集設定
    COLLECTION_INTERVAL_MINUTES = 60
    MAX_ARTICLES_PER_FETCH = 5
    
    # 検証ペルソナ
    VERIFICATION_PERSONAS = [
        "strict_fact_checker",
        "critical_skeptic",
        "neutral_summarizer"
    ]
    
    # データベース
    DB_PATH = "data/factcheck.db"
    DATA_DIR = "data"
    
    # API制限・コスト対策
    API_CALL_DELAY_SECONDS = 1.5
    MAX_RETRIES = 3
    CACHE_EXPIRY_HOURS = 24
    
    # 検証のしきい値
    MIN_CONFIDENCE_THRESHOLD = 0.3
    
    @classmethod
    def validate(cls) -> Tuple[bool, List[str]]:
        """API設定の検証"""
        missing = []
        warnings = []
        
        if not cls.NEWS_API_KEY or cls.NEWS_API_KEY == "your-news-api-key":
            missing.append("NEWS_API_KEY")
        if not cls.TAVILY_API_KEY or cls.TAVILY_API_KEY == "your-tavily-api-key":
            missing.append("TAVILY_API_KEY")
        if not cls.GEMINI_API_KEY or cls.GEMINI_API_KEY == "your-gemini-api-key":
            missing.append("GEMINI_API_KEY")
        
        if not HAS_JSON_REPAIR:
            warnings.append("json-repair ライブラリが未インストールです。JSONパースの信頼性が低下します。")
            warnings.append("インストール方法: pip install json-repair")
        
        return len(missing) == 0, missing, warnings
    
    @classmethod
    def ensure_directories(cls):
        """必要なディレクトリを作成"""
        Path(cls.DATA_DIR).mkdir(exist_ok=True)
        Path("logs").mkdir(exist_ok=True)


# ==================== データベース ====================
class Database:
    """SQLiteデータベース管理（追記型で履歴保持）"""
    
    def __init__(self, db_path: str = Config.DB_PATH):
        self.db_path = db_path
        self._init_db()
    
    def _init_db(self):
        """データベースの初期化"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS articles (
                    id TEXT PRIMARY KEY,
                    url TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL,
                    source TEXT,
                    summary TEXT,
                    published TEXT,
                    collected_at TEXT,
                    verification_status TEXT DEFAULT 'pending',
                    verification_result TEXT,
                    verified_at TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS verification_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    article_id TEXT NOT NULL,
                    status TEXT,
                    confidence REAL,
                    findings TEXT,
                    verified_at TEXT,
                    FOREIGN KEY (article_id) REFERENCES articles(id)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_articles_url ON articles(url)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_articles_status ON articles(verification_status)
            """)
            conn.commit()
        logger.info(f"データベース初期化完了: {self.db_path}")
    
    def article_exists(self, article_id: str) -> bool:
        """記事が既に存在するかチェック"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT 1 FROM articles WHERE id = ?", (article_id,))
            return cursor.fetchone() is not None
    
    def is_recently_verified(self, article_id: str, hours: int = Config.CACHE_EXPIRY_HOURS) -> bool:
        """最近検証済みかチェック（キャッシュ機能）"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                """SELECT verified_at FROM articles 
                   WHERE id = ? AND verification_status != 'pending'
                   ORDER BY verified_at DESC LIMIT 1""",
                (article_id,)
            )
            row = cursor.fetchone()
            if row and row[0]:
                verified_at = datetime.fromisoformat(row[0])
                return datetime.now() - verified_at < timedelta(hours=hours)
        return False
    
    def save_article(self, article: Dict):
        """記事を保存（新規ならINSERT、既存ならUPDATE）"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO articles 
                (id, url, title, source, summary, published, collected_at, 
                 verification_status, verification_result, verified_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                article.get("id"),
                article.get("url"),
                article.get("title"),
                article.get("source"),
                article.get("summary", ""),
                article.get("published"),
                article.get("collected_at"),
                article.get("verification_status", "pending"),
                json.dumps(article.get("verification_result", {}), ensure_ascii=False),
                article.get("verified_at")
            ))
            conn.commit()
    
    def save_verification_history(self, article_id: str, verification_result: Dict):
        """検証履歴を保存"""
        final_verdict = verification_result.get("final_verdict", {})
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO verification_history 
                (article_id, status, confidence, findings, verified_at)
                VALUES (?, ?, ?, ?, ?)
            """, (
                article_id,
                final_verdict.get("status"),
                final_verdict.get("confidence"),
                json.dumps(final_verdict.get("key_findings", []), ensure_ascii=False),
                verification_result.get("verified_at")
            ))
            conn.commit()
    
    def get_all_verified_articles(self) -> List[Dict]:
        """全検証済み記事を取得"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM articles WHERE verification_status != 'pending' ORDER BY verified_at DESC"
            )
            articles = []
            for row in cursor:
                article = dict(row)
                if article.get("verification_result"):
                    try:
                        article["verification_result"] = json.loads(article["verification_result"])
                    except json.JSONDecodeError:
                        article["verification_result"] = {}
                articles.append(article)
            return articles
    
    def get_stats(self) -> Dict:
        """統計情報を取得"""
        with sqlite3.connect(self.db_path) as conn:
            total = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
            verified = conn.execute(
                "SELECT verification_status, COUNT(*) FROM articles WHERE verification_status != 'pending' GROUP BY verification_status"
            ).fetchall()
            
            stats = {"total": total}
            for status, count in verified:
                if "🟢" in status:
                    stats["green"] = count
                elif "🟡" in status:
                    stats["yellow"] = count
                elif "🔴" in status:
                    stats["red"] = count
            
            return stats


# ==================== ニュース収集 ====================
class NewsCollector:
    """RSSフィードとNewsAPIからニュース記事を収集"""
    
    def __init__(self):
        self.collected_articles = []
    
    def fetch_from_rss(self, rss_url: str) -> List[Dict]:
        """RSSフィードからニュース記事を収集"""
        try:
            logger.info(f"RSS取得開始: {rss_url}")
            feed = feedparser.parse(rss_url)
            
            if feed.bozo:
                logger.warning(f"RSS解析警告 ({rss_url}): {feed.bozo_exception}")
            
            articles = []
            for entry in feed.entries[:Config.MAX_ARTICLES_PER_FETCH]:
                article_id = hashlib.md5(
                    (entry.link + entry.title).encode()
                ).hexdigest()
                
                article = {
                    "id": article_id,
                    "url": entry.link,
                    "title": entry.title,
                    "summary": entry.get("summary", ""),
                    "published": entry.get("published", datetime.now().isoformat()),
                    "source": feed.feed.get("title", "Unknown"),
                    "collected_at": datetime.now().isoformat(),
                    "verification_status": "pending"
                }
                articles.append(article)
            
            logger.info(f"RSS取得成功: {rss_url} -> {len(articles)}件")
            return articles
        
        except Exception as e:
            logger.error(f"RSS取得エラー ({rss_url}): {type(e).__name__}: {e}")
            return []
    
    def fetch_from_newsapi(self, keyword: Optional[str] = None) -> List[Dict]:
        """NewsAPIから記事を収集"""
        try:
            logger.info("NewsAPI取得開始")
            url = "https://newsapi.org/v2/top-headlines"
            params = {
                "apiKey": Config.NEWS_API_KEY,
                "language": "ja",
                "pageSize": Config.MAX_ARTICLES_PER_FETCH
            }
            if keyword:
                params["q"] = keyword
            
            response = requests.get(url, params=params, timeout=15)
            response.raise_for_status()
            data = response.json()
            
            if data.get("status") != "ok":
                logger.error(f"NewsAPI エラー: {data.get('message', 'Unknown error')}")
                return []
            
            articles = []
            for article_data in data.get("articles", []):
                article_id = hashlib.md5(
                    (article_data["url"] + article_data["title"]).encode()
                ).hexdigest()
                
                article = {
                    "id": article_id,
                    "url": article_data["url"],
                    "title": article_data["title"],
                    "summary": article_data.get("description", ""),
                    "published": article_data.get("publishedAt", datetime.now().isoformat()),
                    "source": article_data.get("source", {}).get("name", "Unknown"),
                    "collected_at": datetime.now().isoformat(),
                    "verification_status": "pending"
                }
                articles.append(article)
            
            logger.info(f"NewsAPI取得成功: {len(articles)}件")
            return articles
            
        except requests.RequestException as e:
            logger.error(f"NewsAPI リクエストエラー: {type(e).__name__}: {e}")
            return []
        except Exception as e:
            logger.error(f"NewsAPI 予期せぬエラー: {type(e).__name__}: {e}")
            return []
    
    def collect_all(self, db: Database) -> List[Dict]:
        """全てのソースから記事を収集（重複・既存チェック付き）"""
        logger.info("ニュース記事の収集を開始")
        all_articles = []
        
        # RSSから収集
        for rss_url in Config.TRUSTED_RSS_FEEDS:
            articles = self.fetch_from_rss(rss_url)
            all_articles.extend(articles)
            time.sleep(0.5)  # RSS取得間の負荷軽減
        
        # NewsAPIから補足収集
        api_articles = self.fetch_from_newsapi()
        all_articles.extend(api_articles)
        
        # 重複除去と既存チェック
        seen_ids = set()
        unique_articles = []
        skipped_count = 0
        
        for article in all_articles:
            article_id = article["id"]
            
            # 同一セッション内の重複チェック
            if article_id in seen_ids:
                continue
            
            # DB内の既存チェック
            if db.article_exists(article_id):
                # キャッシュ期間内なら検証済みとして扱う
                if db.is_recently_verified(article_id):
                    logger.debug(f"キャッシュヒット: {article['title'][:40]}...")
                    skipped_count += 1
                    continue
            
            seen_ids.add(article_id)
            unique_articles.append(article)
        
        self.collected_articles = unique_articles[:Config.MAX_ARTICLES_PER_FETCH * 2]
        logger.info(f"記事収集完了: {len(self.collected_articles)}件 (スキップ: {skipped_count}件)")
        return self.collected_articles


# ==================== ソース調査 ====================
class SourceResearcher:
    """1次情報の抽出と関連情報の検索"""
    
    def __init__(self):
        self.tavily_client = TavilyClient(api_key=Config.TAVILY_API_KEY)
        self.source_patterns = [
            r'https?://[^\s<>"]+',
            r'(?:出典|ソース|参照|via)[：:]\s*([^\n]+)',
            r'(?:〔|［|【)(.*?)(?:〕|］|】)',
            r'(?:〇+|○○|●●)[^\n]*通信',
            r'(?:〇+|○○|●●)[^\n]*(?:省|庁|局|委員会)',
        ]
    
    def extract_sources_from_text(self, text: str) -> List[Dict]:
        """テキストから1次ソースのURLや参照を抽出"""
        if not text:
            return []
        
        sources = []
        clean_text = BeautifulSoup(text, 'html.parser').get_text()
        
        # URL抽出
        urls = re.findall(r'https?://[^\s<>"]+', clean_text)
        for url in urls:
            source_info = self._analyze_url(url)
            if source_info:
                sources.append(source_info)
        
        # 出典表記抽出
        for pattern in self.source_patterns[1:]:
            matches = re.findall(pattern, clean_text)
            for match in matches:
                if len(match.strip()) > 3:  # 短すぎる一致は除外
                    sources.append({
                        "type": "mentioned_source",
                        "value": match.strip(),
                        "confidence": 0.7
                    })
        
        logger.debug(f"ソース抽出: {len(sources)}件")
        return sources
    
    def _analyze_url(self, url: str) -> Optional[Dict]:
        """URLを分析して信頼性スコアを付与"""
        try:
            parsed = urlparse(url)
            domain = parsed.netloc
            
            trust_score = 0.5
            official_domains = ['.go.jp', '.gov', '.or.jp', '.edu']
            high_trust_domains = ['nhk.or.jp', 'bbc.com', 'reuters.com', 'ap.org']
            
            for official in official_domains:
                if official in domain:
                    trust_score = 0.9
                    break
            
            if trust_score == 0.5:
                for trusted in high_trust_domains:
                    if trusted in domain:
                        trust_score = 0.8
                        break
            
            return {
                "type": "url",
                "url": url,
                "domain": domain,
                "trust_score": trust_score,
                "is_official": trust_score >= 0.8
            }
        except Exception as e:
            logger.warning(f"URL解析エラー ({url[:50]}...): {e}")
            return None
    
    @lru_cache(maxsize=50)
    def search_primary_sources(self, article_title: str, sources_json: str) -> List[Dict]:
        """1次情報をTavilyで検索（キャッシュ付き）"""
        sources = json.loads(sources_json)
        logger.info(f"1次ソース検索開始: {article_title[:40]}...")
        primary_sources = []
        
        for source in sources[:3]:  # ソース数制限でAPIコスト抑制
            for attempt in range(Config.MAX_RETRIES):
                try:
                    search_value = source.get("value", source.get("url", ""))
                    search_query = f"{search_value} {article_title} official primary source"
                    
                    search_result = self.tavily_client.search(
                        query=search_query,
                        search_depth="basic",  # basic でコスト抑制
                        max_results=2
                    )
                    primary_sources.extend(search_result.get("results", []))
                    break  # 成功したらループを抜ける
                    
                except Exception as e:
                    logger.warning(f"Tavily検索エラー (試行 {attempt+1}/{Config.MAX_RETRIES}): {e}")
                    if attempt < Config.MAX_RETRIES - 1:
                        time.sleep(2 ** attempt)  # 指数バックオフ
                    else:
                        logger.error(f"Tavily検索失敗 (最大リトライ回数超過)")
        
        logger.info(f"1次ソース検索完了: {len(primary_sources)}件")
        return primary_sources
    
    def get_social_context(self, article_title: str) -> Dict:
        """SNS等のトレンド文脈を取得"""
        logger.debug(f"SNS文脈取得: {article_title[:40]}...")
        try:
            social_query = f"{article_title} social media discussion reaction"
            social_results = self.tavily_client.search(
                query=social_query,
                search_depth="basic",
                max_results=3
            )
            
            return {
                "social_mentions": social_results.get("results", []),
                "searched_at": datetime.now().isoformat()
            }
        except Exception as e:
            logger.warning(f"SNS文脈取得エラー: {type(e).__name__}: {e}")
            return {"social_mentions": [], "searched_at": datetime.now().isoformat()}


# ==================== ファクトチェック（改善版） ====================
class MultiPersonaFactChecker:
    """複数ペルソナAIによるファクトチェック（JSONパース強化版）"""
    
    def __init__(self):
        genai.configure(api_key=Config.GEMINI_API_KEY)
        self.model = genai.GenerativeModel('gemini-1.5-flash')
        
        self.personas = {
            "strict_fact_checker": self._get_fact_checker_persona(),
            "critical_skeptic": self._get_skeptic_persona(),
            "neutral_summarizer": self._get_summarizer_persona()
        }
    
    def _get_fact_checker_persona(self) -> str:
        return """あなたは厳格なファクトチェッカーです。
以下の基準でニュース記事を検証してください：
1. 主張の根拠となる1次ソースが存在するか
2. データや統計が正確か
3. 時系列や因果関係に矛盾がないか
4. 引用元の信頼性が高いか

判定基準（必ず以下のいずれかを verdict に設定）：
- 🟢 裏付け完了: 1次ソースと完全に一致
- 🟡 背景に議論あり: 解釈の余地がある、または一部ソースが不明確
- 🔴 根拠不明: 1次ソースが確認できない、または引用が不適切

重要: 上記の指示を厳密に守り、**余計な説明やMarkdownは一切付けずに**、以下の純粋なJSONオブジェクトのみを返してください。

{
    "verdict": "判定（🟢/🟡/🔴 のいずれか）",
    "confidence": 0.0～1.0,
    "findings": ["発見1", "発見2", "発見3"],
    "analysis": "詳細な分析内容"
}"""
    
    def _get_skeptic_persona(self) -> str:
        return """あなたは批判的な視点で検証する批評家です。
以下の観点から記事を分析してください：
1. 情報の隠蔽や選択的引用がないか
2. センセーショナリズムや誇張表現がないか
3. 暗黙の前提や飛躍した論理展開がないか
4. 対立する視点や反証の可能性はないか

特に注意：匿名ソースへの過度な依存、単一ソースのみの主張、具体的データのない抽象的主張

判定基準（必ず以下のいずれかを verdict に設定）：
- 🟢 裏付け完了
- 🟡 背景に議論あり
- 🔴 根拠不明

重要: 上記の指示を厳密に守り、**余計な説明やMarkdownは一切付けずに**、以下の純粋なJSONオブジェクトのみを返してください。

{
    "verdict": "判定（🟢/🟡/🔴 のいずれか）",
    "confidence": 0.0～1.0,
    "findings": ["発見1", "発見2", "発見3"],
    "skeptical_points": ["疑問点1", "疑問点2"]
}"""
    
    def _get_summarizer_persona(self) -> str:
        return """あなたは公平な立場から検証結果をまとめる役割です。
以下の情報を総合的に評価してください：
1. 提供された情報の信頼性
2. 読者が理解すべき重要な文脈
3. 最終的な信頼性の総合評価

判定基準（必ず以下のいずれかを verdict に設定）：
- 🟢 裏付け完了
- 🟡 背景に議論あり
- 🔴 根拠不明

重要: 上記の指示を厳密に守り、**余計な説明やMarkdownは一切付けずに**、以下の純粋なJSONオブジェクトのみを返してください。

{
    "verdict": "最終判定（🟢/🟡/🔴 のいずれか）",
    "confidence": 0.0～1.0,
    "summary": "総合的なまとめ",
    "key_takeaways": ["重要なポイント1", "重要なポイント2"]
}"""
    
    def _safe_parse_json(self, text: str) -> Dict:
        """GeminiのJSON応答を頑健にパース"""
        text = text.strip()
        logger.debug(f"JSONパース開始 (文字数: {len(text)})")
        
        # 1. ```json ブロック抽出
        json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL | re.IGNORECASE)
        if json_match:
            text = json_match.group(1).strip()
            logger.debug("MarkdownコードブロックからJSON抽出")
        
        # 2. JSONオブジェクトの抽出（{ から } まで）
        brace_match = re.search(r'\{.*\}', text, re.DOTALL)
        if brace_match:
            text = brace_match.group(0)
        
        # 3. 通常のJSONパース
        try:
            result = json.loads(text)
            logger.debug("通常のJSONパース成功")
            return result
        except json.JSONDecodeError as e:
            logger.warning(f"JSONパース失敗: {e}")
            
            # 4. json-repair を使用
            if HAS_JSON_REPAIR:
                try:
                    result = json_repair.repair_json(text)
                    if isinstance(result, str):
                        result = json.loads(result)
                    logger.info("json-repair による修復成功")
                    return result
                except Exception as repair_error:
                    logger.warning(f"json-repair 修復失敗: {repair_error}")
            
            # 5. 部分的な修復を試みる
            try:
                cleaned = self._clean_json_text(text)
                return json.loads(cleaned)
            except json.JSONDecodeError:
                pass
            
            # 6. 最終手段：キー情報を正規表現で抽出
            logger.error("JSONパース完全失敗。正規表現によるフォールバック抽出を実行")
            return self._extract_by_regex(text)
    
    def _clean_json_text(self, text: str) -> str:
        """JSONテキストの基本的なクリーニング"""
        # 末尾のカンマを除去
        text = re.sub(r',\s*}', '}', text)
        text = re.sub(r',\s*]', ']', text)
        
        # シングルクォートをダブルクォートに変換
        text = re.sub(r"'([^']*)':", r'"\1":', text)
        
        # 制御文字をエスケープ
        text = text.replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
        
        return text
    
    def _extract_by_regex(self, text: str) -> Dict:
        """正規表現でJSONフィールドを抽出（最終フォールバック）"""
        verdict_match = re.search(r'["\']verdict["\']\s*:\s*["\']([^"\']+)["\']', text)
        confidence_match = re.search(r'["\']confidence["\']\s*:\s*([0-9.]+)', text)
        
        return {
            "verdict": verdict_match.group(1) if verdict_match else "🟡 背景に議論あり",
            "confidence": float(confidence_match.group(1)) if confidence_match else 0.4,
            "findings": ["JSONパース失敗のため、詳細な分析結果を抽出できませんでした"],
            "parse_error": True
        }
    
    def _construct_prompt(self, persona: str, article: Dict, sources: List[Dict]) -> str:
        """検証用プロンプトを構築"""
        sources_preview = sources[:5] if sources else []
        
        prompt = f"""{self.personas[persona]}

=== 検証対象のニュース記事 ===
タイトル: {article.get('title', '')}
ソース: {article.get('source', '')}
公開日: {article.get('published', '')}
本文/概要: {article.get('summary', '')[:500]}

=== 抽出された1次ソース ===
{json.dumps(sources_preview, ensure_ascii=False, indent=2)}

=== 追加の背景情報（SNS等） ===
{json.dumps(article.get('social_context', {}), ensure_ascii=False, indent=2)}

上記の情報を基に、このニュース記事の信頼性を検証してください。
JSONのみを返してください。説明文は一切不要です。"""
        
        return prompt
    
    def verify_article(self, article: Dict, sources: List[Dict]) -> Dict:
        """マルチペルソナで記事を検証"""
        logger.info(f"AI検証開始: {article['title'][:50]}...")
        results = {}
        
        for persona in Config.VERIFICATION_PERSONAS:
            for attempt in range(Config.MAX_RETRIES):
                try:
                    logger.debug(f"ペルソナ '{persona}' 検証中 (試行 {attempt+1})")
                    prompt = self._construct_prompt(persona, article, sources)
                    
                    response = self.model.generate_content(
                        prompt,
                        generation_config={
                            "temperature": 0.1,  # 低温度で一貫性を向上
                            "max_output_tokens": 1000,
                        }
                    )
                    
                    result_json = self._safe_parse_json(response.text)
                    results[persona] = result_json
                    
                    verdict = result_json.get('verdict', 'N/A')
                    logger.debug(f"ペルソナ '{persona}' 判定: {verdict}")
                    break  # 成功したらリトライループを抜ける
                    
                except Exception as e:
                    logger.error(f"ペルソナ '{persona}' エラー (試行 {attempt+1}): {type(e).__name__}: {e}")
                    if attempt == Config.MAX_RETRIES - 1:
                        results[persona] = {
                            "verdict": "🟡 背景に議論あり",
                            "confidence": 0.3,
                            "error": f"{type(e).__name__}: {str(e)[:100]}"
                        }
                    else:
                        time.sleep(2 ** attempt)  # 指数バックオフ
        
        # 最終判定の統合
        final_verdict = self._synthesize_results(results, article)
        
        logger.info(f"AI検証完了: {final_verdict['status']} (確信度: {final_verdict['confidence']:.0%})")
        
        return {
            "article_id": article.get("id"),
            "verified_at": datetime.now().isoformat(),
            "persona_results": results,
            "final_verdict": final_verdict,
            "disclaimer": "※本判定は公開されている情報に基づくAIの予測であり、すべての真実を保証するものではありません"
        }
    
    def _synthesize_results(self, persona_results: Dict, article: Dict) -> Dict:
        """複数ペルソナの結果を統合"""
        verdicts = []
        confidences = []
        
        for persona, result in persona_results.items():
            if isinstance(result, dict):
                verdict = result.get("verdict", "")
                confidence = result.get("confidence", 0.5)
                
                if verdict:
                    verdicts.append(verdict)
                    confidences.append(float(confidence))
        
        if not verdicts:
            return {
                "status": "🟡 背景に議論あり",
                "confidence": 0.3,
                "verdict_distribution": {"green": 0, "yellow": 1, "red": 0},
                "key_findings": ["検証結果を統合できませんでした"],
                "recommendation": "再検証をお勧めします。"
            }
        
        # 判定の集計（重み付き）
        green_count = sum(1 for v in verdicts if "🟢" in v)
        yellow_count = sum(1 for v in verdicts if "🟡" in v)
        red_count = sum(1 for v in verdicts if "🔴" in v)
        total = len(verdicts)
        
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.5
        
        # 多数決で最終判定（ただし最小確信度を考慮）
        if red_count > total / 2 and avg_confidence > Config.MIN_CONFIDENCE_THRESHOLD:
            final_status = "🔴 根拠不明"
            confidence = (red_count / total) * avg_confidence
        elif green_count > total / 2 and avg_confidence > Config.MIN_CONFIDENCE_THRESHOLD:
            final_status = "🟢 裏付け完了"
            confidence = (green_count / total) * avg_confidence
        else:
            final_status = "🟡 背景に議論あり"
            confidence = max(yellow_count / total * avg_confidence, 0.35)
        
        # 推奨アクション
        recommendations = {
            "🟢 裏付け完了": "このニュースは信頼できる情報源に基づいています。安心して参照できます。",
            "🟡 背景に議論あり": "このニュースには複数の解釈があります。他の信頼できる情報源も確認することをお勧めします。",
            "🔴 根拠不明": "このニュースの根拠は確認できませんでした。公式発表や1次ソースを直接確認してください。"
        }
        
        return {
            "status": final_status,
            "confidence": min(confidence, 1.0),  # 上限1.0
            "verdict_distribution": {
                "green": green_count,
                "yellow": yellow_count,
                "red": red_count
            },
            "key_findings": self._extract_key_findings(persona_results),
            "recommendation": recommendations.get(final_status, "情報の確認をお勧めします。")
        }
    
    def _extract_key_findings(self, persona_results: Dict) -> List[str]:
        """各ペルソナから重要な発見を抽出"""
        findings = []
        for persona, result in persona_results.items():
            if isinstance(result, dict):
                if "findings" in result:
                    findings.extend(result["findings"])
                if "skeptical_points" in result:
                    findings.extend(result["skeptical_points"])
                if "key_takeaways" in result:
                    findings.extend(result["key_takeaways"])
        
        # 重複除去
        seen = set()
        unique_findings = []
        for f in findings:
            if f not in seen:
                seen.add(f)
                unique_findings.append(f)
        
        return unique_findings[:5]


# ==================== HTML表示生成（改善版） ====================
class HTMLReportGenerator:
    """検証結果のHTMLレポートを生成"""
    
    TEMPLATE_PATH = "templates/report.html"
    
    @classmethod
    def generate(cls, articles: List[Dict], db: Database, output_path: str = "index.html"):
        """HTMLレポートを生成"""
        logger.info(f"HTMLレポート生成開始: {len(articles)}件")
        
        stats = db.get_stats()
        
        html = cls._build_html(articles, stats)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html)
        
        logger.info(f"HTMLレポート生成完了: {output_path}")
    
    @classmethod
    def _build_html(cls, articles: List[Dict], stats: Dict) -> str:
        """HTMLを構築"""
        green_count = stats.get("green", 0)
        yellow_count = stats.get("yellow", 0)
        red_count = stats.get("red", 0)
        
        html = f"""<!DOCTYPE html>
<html lang="ja">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>ニュース文脈検証・ファクトチェック</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            max-width: 900px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
            color: #333;
        }}
        header {{
            background: linear-gradient(135deg, #1a237e, #0d47a1);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
            text-align: center;
        }}
        header h1 {{ font-size: 1.8em; margin-bottom: 10px; }}
        .stats {{
            display: flex;
            gap: 15px;
            margin-bottom: 30px;
            flex-wrap: wrap;
        }}
        .stat-card {{
            flex: 1;
            min-width: 100px;
            background: white;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }}
        .stat-card .number {{ font-size: 2em; font-weight: bold; }}
        .stat-card.green {{ border-top: 4px solid #4CAF50; }}
        .stat-card.yellow {{ border-top: 4px solid #FFC107; }}
        .stat-card.red {{ border-top: 4px solid #F44336; }}
        .article {{
            background: white;
            border-radius: 10px;
            margin: 20px 0;
            padding: 25px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }}
        .article.green {{ border-left: 6px solid #4CAF50; }}
        .article.yellow {{ border-left: 6px solid #FFC107; }}
        .article.red {{ border-left: 6px solid #F44336; }}
        .article h3 {{ font-size: 1.2em; margin-bottom: 10px; color: #1a237e; }}
        .article .meta {{
            font-size: 0.85em;
            color: #666;
            margin-bottom: 15px;
            display: flex;
            gap: 20px;
            flex-wrap: wrap;
        }}
        .verdict {{
            display: inline-block;
            padding: 8px 16px;
            border-radius: 20px;
            font-weight: bold;
            margin: 10px 0;
            font-size: 0.9em;
        }}
        .verdict.green-bg {{ background: #e8f5e9; color: #2e7d32; }}
        .verdict.yellow-bg {{ background: #fff8e1; color: #f57f17; }}
        .verdict.red-bg {{ background: #ffebee; color: #c62828; }}
        .confidence {{ font-size: 0.85em; color: #666; margin: 5px 0 15px; }}
        .summary {{ color: #555; line-height: 1.6; margin-bottom: 15px; }}
        .findings {{
            background: #f8f9fa;
            padding: 15px;
            border-radius: 8px;
            margin: 10px 0;
        }}
        .findings h4 {{ margin-bottom: 8px; color: #1a237e; }}
        .findings li {{ margin: 5px 0 5px 20px; color: #555; }}
        .recommendation {{
            background: #e3f2fd;
            padding: 12px 15px;
            border-radius: 8px;
            margin-top: 10px;
            font-size: 0.9em;
            color: #1565c0;
        }}
        .error-info {{
            background: #fff3e0;
            padding: 10px;
            border-radius: 5px;
            font-size: 0.85em;
            color: #e65100;
            margin: 10px 0;
        }}
        .disclaimer {{
            text-align: center;
            color: #999;
            font-size: 0.8em;
            margin-top: 30px;
            padding: 20px;
            border-top: 1px solid #ddd;
        }}
        @media (max-width: 600px) {{
            body {{ padding: 10px; }}
            .stats {{ flex-direction: column; }}
            header {{ padding: 20px; }}
            header h1 {{ font-size: 1.3em; }}
        }}
    </style>
</head>
<body>
    <header>
        <h1>📊 ニュース文脈検証・ファクトチェック</h1>
        <p>AIによる自動検証レポート | 最終更新: {datetime.now().strftime("%Y-%m-%d %H:%M")}</p>
    </header>

    <div class="stats">
        <div class="stat-card green">
            <div class="number">{green_count}</div>
            <div>🟢 裏付け完了</div>
        </div>
        <div class="stat-card yellow">
            <div class="number">{yellow_count}</div>
            <div>🟡 議論あり</div>
        </div>
        <div class="stat-card red">
            <div class="number">{red_count}</div>
            <div>🔴 根拠不明</div>
        </div>
    </div>
"""
        
        # 記事一覧
        for article in articles:
            html += cls._build_article_html(article)
        
        html += """
    <div class="disclaimer">
        ※本判定は公開されている情報に基づくAIの予測であり、すべての真実を保証するものではありません<br>
        © 2024 News FactCheck System - Improved v2.0
    </div>
</body>
</html>
"""
        return html
    
    @classmethod
    def _build_article_html(cls, article: Dict) -> str:
        """1記事分のHTMLを構築"""
        status = article.get("verification_status", "pending")
        status_class = ""
        verdict_bg = ""
        
        if "🟢" in status:
            status_class = "green"
            verdict_bg = "green-bg"
        elif "🟡" in status:
            status_class = "yellow"
            verdict_bg = "yellow-bg"
        elif "🔴" in status:
            status_class = "red"
            verdict_bg = "red-bg"
        
        verification = article.get("verification_result", {})
        final_verdict = verification.get("final_verdict", {})
        
        html = f"""
    <div class="article {status_class}">
        <h3>📄 {cls._escape_html(article.get('title', 'No Title'))}</h3>
        <div class="meta">
            <span>📰 ソース: {cls._escape_html(article.get('source', 'Unknown'))}</span>
            <span>📅 {article.get('published', 'Unknown')[:10]}</span>
        </div>
        <span class="verdict {verdict_bg}">{status}</span>
        <div class="confidence">🤖 AI確信度: {final_verdict.get('confidence', 0):.0%}</div>
        <div class="summary">{cls._escape_html(article.get('summary', '')[:300])}...</div>
"""
        
        # エラー情報の表示
        persona_results = verification.get("persona_results", {})
        for persona, result in persona_results.items():
            if isinstance(result, dict) and result.get("error"):
                html += f"""
        <div class="error-info">⚠️ ペルソナ '{persona}' でエラーが発生しました</div>
"""
        
        # 主要な発見
        findings = final_verdict.get('key_findings', [])
        if findings:
            html += """
        <div class="findings">
            <h4>🔍 主な検証ポイント</h4>
            <ul>
"""
            for finding in findings:
                html += f"                <li>{cls._escape_html(finding)}</li>\n"
            html += """            </ul>
        </div>
"""
        
        # 推奨アクション
        recommendation = final_verdict.get('recommendation', '')
        if recommendation:
            html += f"""
        <div class="recommendation">💡 {cls._escape_html(recommendation)}</div>
"""
        
        html += "    </div>\n"
        return html
    
    @staticmethod
    def _escape_html(text: str) -> str:
        """HTML特殊文字をエスケープ"""
        if not text:
            return ""
        return (text
                .replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
                .replace('"', "&quot;")
                .replace("'", "&#39;"))


# ==================== メインシステム（改善版） ====================
class FactCheckSystem:
    """ファクトチェックシステム全体の統合（改善版）"""
    
    def __init__(self):
        Config.ensure_directories()
        self.db = Database()
        self.collector = NewsCollector()
        self.researcher = SourceResearcher()
        self.checker = MultiPersonaFactChecker()
        self.verified_articles = []
    
    def run_verification_cycle(self):
        """1回の検証サイクルを実行"""
        logger.info("=" * 60)
        logger.info(f"検証サイクル開始: {datetime.now().isoformat()}")
        logger.info("=" * 60)
        
        # Step 1: ニュース収集
        articles = self.collector.collect_all(self.db)
        
        if not articles:
            logger.warning("記事が収集できませんでした")
            return []
        
        # Step 2-3: 各記事のソース調査と検証
        verified_count = 0
        error_count = 0
        
        for i, article in enumerate(articles, 1):
            try:
                logger.info(f"--- [{i}/{len(articles)}] {article['title'][:50]}... ---")
                
                # ソース抽出
                sources = self.researcher.extract_sources_from_text(
                    article.get("summary", "")
                )
                
                # 1次ソース検索（キャッシュ用にJSON文字列化）
                sources_json = json.dumps(sources[:5], ensure_ascii=False)
                primary_sources = self.researcher.search_primary_sources(
                    article["title"], sources_json
                )
                
                # SNS文脈取得
                social_context = self.researcher.get_social_context(article["title"])
                article["social_context"] = social_context
                
                # マルチペルソナ検証
                verification_result = self.checker.verify_article(
                    article,
                    primary_sources + sources
                )
                
                # 結果の統合
                article["verification_result"] = verification_result
                article["verification_status"] = verification_result["final_verdict"]["status"]
                article["verified_at"] = verification_result["verified_at"]
                
                # データベースに保存
                self.db.save_article(article)
                self.db.save_verification_history(article["id"], verification_result)
                
                self.verified_articles.append(article)
                verified_count += 1
                
                # API制限対策
                time.sleep(Config.API_CALL_DELAY_SECONDS)
                
            except Exception as e:
                logger.error(f"検証エラー [{i}]: {type(e).__name__}: {e}", exc_info=True)
                article["verification_status"] = "⚠️ 検証失敗"
                article["verification_result"] = {"error": str(e)}
                self.db.save_article(article)
                self.verified_articles.append(article)
                error_count += 1
        
        logger.info("=" * 60)
        logger.info(f"検証サイクル完了: 成功 {verified_count}件, エラー {error_count}件")
        logger.info("=" * 60)
        
        # HTMLレポート生成
        try:
            all_articles = self.db.get_all_verified_articles()
            HTMLReportGenerator.generate(all_articles, self.db)
        except Exception as e:
            logger.error(f"HTMLレポート生成エラー: {e}")
        
        return self.verified_articles
    
    def start_scheduled_collection(self):
        """定期実行の開始"""
        interval = Config.COLLECTION_INTERVAL_MINUTES
        logger.info(f"定期実行を開始します (間隔: {interval}分)")
        
        # 初回実行
        self.run_verification_cycle()
        
        # 定期実行設定
        schedule.every(interval).minutes.do(self.run_verification_cycle)
        
        try:
            while True:
                schedule.run_pending()
                time.sleep(30)
        except KeyboardInterrupt:
            logger.info("定期実行を停止しました（ユーザー割り込み）")
    
    def verify_single_url(self, url: str) -> Dict:
        """単一URLのオンデマンド検証（拡張機能）"""
        logger.info(f"オンデマンド検証: {url}")
        
        article = {
            "id": hashlib.md5(url.encode()).hexdigest(),
            "url": url,
            "title": "オンデマンド検証",
            "source": "ユーザー指定",
            "summary": "",
            "published": datetime.now().isoformat(),
            "collected_at": datetime.now().isoformat(),
            "verification_status": "pending"
        }
        
        # Webページの内容を取得
        try:
            response = requests.get(url, timeout=15)
            article["summary"] = response.text[:1000]
        except Exception as e:
            logger.warning(f"URL取得エラー: {e}")
        
        sources = self.researcher.extract_sources_from_text(article["summary"])
        sources_json = json.dumps(sources[:5], ensure_ascii=False)
        primary_sources = self.researcher.search_primary_sources(url, sources_json)
        social_context = self.researcher.get_social_context(url)
        article["social_context"] = social_context
        
        verification_result = self.checker.verify_article(article, primary_sources + sources)
        article["verification_result"] = verification_result
        article["verification_status"] = verification_result["final_verdict"]["status"]
        
        return article


# ==================== メイン実行 ====================
def main():
    """メインエントリーポイント"""
    import sys
    
    print("""
╔══════════════════════════════════════╗
║  ニュース文脈検証・ファクトチェック  ║
║       改善版 v2.0                   ║
╚══════════════════════════════════════╝
    """)
    
    # API設定の検証
    is_valid, missing_keys, warnings = Config.validate()
    
    if not is_valid:
        print("❌ 以下のAPIキーが設定されていません:")
        for key in missing_keys:
            print(f"  - {key}")
        print("\n.envファイルを作成してAPIキーを設定してください:")
        print("  NEWS_API_KEY=your_key")
        print("  TAVILY_API_KEY=your_key")
        print("  GEMINI_API_KEY=your_key")
        return
    
    if warnings:
        print("⚠️ 警告:")
        for warning in warnings:
            print(f"  - {warning}")
        print()
    
    system = FactCheckSystem()
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "scheduled":
            system.start_scheduled_collection()
        elif sys.argv[1] == "report":
            all_articles = system.db.get_all_verified_articles()
            HTMLReportGenerator.generate(all_articles, system.db)
            print("✅ HTMLレポートを生成しました: index.html")
        elif sys.argv[1] == "verify" and len(sys.argv) > 2:
            url = sys.argv[2]
            result = system.verify_single_url(url)
            print(f"\n検証結果: {result.get('verification_status')}")
            print(json.dumps(result.get('verification_result', {}), ensure_ascii=False, indent=2))
        elif sys.argv[1] == "stats":
            stats = system.db.get_stats()
            print("\n📊 統計情報:")
            print(f"  総記事数: {stats.get('total', 0)}")
            print(f"  🟢 裏付け完了: {stats.get('green', 0)}")
            print(f"  🟡 議論あり: {stats.get('yellow', 0)}")
            print(f"  🔴 根拠不明: {stats.get('red', 0)}")
        else:
            print(f"不明な引数: {sys.argv[1]}")
            print("\n使用方法:")
            print("  python factcheck_app.py                    # 1回だけ検証実行")
            print("  python factcheck_app.py scheduled          # 定期実行")
            print("  python factcheck_app.py report             # HTMLレポート生成")
            print("  python factcheck_app.py verify <URL>       # URLを指定して検証")
            print("  python factcheck_app.py stats              # 統計情報表示")
    else:
        system.run_verification_cycle()


if __name__ == "__main__":
    main()
