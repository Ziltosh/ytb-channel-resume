class YTBChannelResumeError(Exception):
    """Base exception for ytb-channel-resume"""
    pass


class YouTubeError(YTBChannelResumeError):
    """YouTube-related errors"""
    pass


class TranscriptError(YTBChannelResumeError):
    """Transcript extraction/processing errors"""
    pass


class IndexingError(YTBChannelResumeError):
    """Indexing-related errors"""
    pass


class AIError(YTBChannelResumeError):
    """AI provider-related errors"""
    pass


class ConfigError(YTBChannelResumeError):
    """Configuration-related errors"""
    pass
