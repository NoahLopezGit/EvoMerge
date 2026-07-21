from pydantic import BaseModel
from typing import Optional
from uuid import uuid4

class Action(BaseModel):
    """
    Schema for actions. Can be move, etc. Affects player.
    Should this be handled in the player?
    """
    lobby_id: str
    player_id : str
    action_type : str
    direction : Optional[str] = None

class SignUpRequest(BaseModel):
    name: str

class PlayerRequest(BaseModel): # where does this go?
    def __init__(self, name: str):
        self.name = name
        self.uuid = uuid4()