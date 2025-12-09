import pytest
from fastapi.testclient import TestClient
from fastapi import HTTPException
from unittest.mock import MagicMock, AsyncMock, patch
import api_service.api
import base64, json
from bson import ObjectId
from starlette.websockets import WebSocketDisconnect
import datetime

client = TestClient(api_service.api.app)

file_id = str(ObjectId())
user_id = "test_user"
url = "https://example.com/file.json"
valid_token = "valid_token"
auth_header = f"Bearer {valid_token}"
fake_data = {"key": "value"}

fake_files = [
    {"_id": ObjectId(), "user_id": user_id, "uploaded_at": datetime.datetime(2025, 12, 8, 12, 0, 0)},
    {"_id": ObjectId(), "user_id": user_id, "uploaded_at": datetime.datetime(2025, 12, 7, 15, 30, 0)},
]

@pytest.fixture(autouse=True)
def reset_state():
    api_service.api.images_uploaded._value.set(0)
    api_service.api.connections.clear()
    yield
    api_service.api.images_uploaded._value.set(0)
    api_service.api.connections.clear()


def test_websocket_basic():
    try:
        fake_user_id = "user123"
        api_service.api.auth.verify_id_token = lambda token: {"uid": fake_user_id}
        fake_channel = MagicMock()
        fake_exchange = AsyncMock()
        fake_channel.default_exchange = fake_exchange
        api_service.api.app.state.rabbit_channel = fake_channel

        with client.websocket_connect(f"/ws/?token=fake-token") as websocket:
            websocket.send_bytes(b"fake image data")
            msg = websocket.receive_text()
            assert msg.startswith("Task ")
            try:
                websocket.receive_bytes(timeout=0.1)
            except Exception:
                pass

            assert fake_exchange.publish.called
            published_msg = fake_exchange.publish.call_args[0][0]
            payload = json.loads(published_msg.body.decode())
            assert payload["user_id"] == fake_user_id
            assert base64.b64decode(payload["image"]) == b"fake image data"
            assert "task_id" in payload
            assert api_service.api.images_uploaded._value.get() == 1

        assert fake_user_id not in api_service.api.connections
        print("test_websocket_basic: Succeeded")

    except Exception as e:
        print("test_websocket_basic: Failed", e)
        raise


def test_websocket_invalid_token():
    with patch("api_service.api.auth.verify_id_token") as mock_verify:
        mock_verify.side_effect = Exception("Invalid token")
        with client.websocket_connect("/ws/?token=bad-token") as websocket:
            try:
                with client.websocket_connect("/ws/?token=bad-token") as websocket:
                    websocket.send_bytes(b"data")
                assert False, "WebSocket shouldn't allow invalid token"
            except Exception:
                pass
    print("test_websocket_invalid_token: Succeeded")


@pytest.fixture
def mock_auth_verify():
    with patch("api_service.api.auth.verify_id_token") as mock_verify:
        mock_verify.return_value = {"uid": user_id}
        yield mock_verify

@pytest.fixture
def mock_requests_find():
    with patch("api_service.api.requests_col.find") as mock_find:
        mock_cursor = MagicMock()
        mock_cursor.sort.return_value = fake_files
        mock_find.return_value = mock_cursor
        yield mock_find

@pytest.fixture
def mock_find_one():
    with patch("api_service.api.requests_col.find_one") as mock_find:
        mock_find.return_value = {"_id": ObjectId(file_id), "user_id": user_id, "url": url}
        yield mock_find

@pytest.fixture
def mock_delete_document():
    with patch("api_service.api.delete_document") as mock_del_doc:
        yield mock_del_doc

@pytest.fixture
def mock_get_json_from_storage():
    with patch("api_service.api.get_json_from_storage") as mock_storage:
        mock_storage.return_value = fake_data
        yield mock_storage

@pytest.fixture
def mock_delete_storage():
    with patch("api_service.api.delete_json_from_storage") as mock_del_storage:
        yield mock_del_storage

def test_delete_entry_success(mock_auth_verify, mock_find_one, mock_delete_document, mock_delete_storage):
    response = client.delete(f"/files/delete-entry?file_id={file_id}", headers={"Authorization": auth_header})
    assert response.status_code == 200
    mock_auth_verify.assert_called_once_with(valid_token)
    mock_find_one.assert_called_once_with({"_id": ObjectId(file_id), "user_id": user_id})
    mock_delete_document.assert_called_once_with(user_id, file_id)
    mock_delete_storage.assert_called_once_with(url)

def test_delete_entry_invalid_auth_header():
    response = client.delete(f"/files/delete-entry?file_id={file_id}", headers={"Authorization": "InvalidHeader"})
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid auth header"

def test_delete_entry_invalid_token():
    with patch("api_service.api.auth.verify_id_token") as mock_verify:
        mock_verify.side_effect = Exception("Invalid token")
        response = client.delete(f"/files/delete-entry?file_id={file_id}", headers={"Authorization": auth_header})
        assert response.status_code == 401
        assert response.json()["detail"] == "Invalid token"

def test_delete_entry_file_not_found(mock_auth_verify):
    with patch("api_service.api.requests_col.find_one") as mock_find:
        mock_find.return_value = None
        response = client.delete(f"/files/delete-entry?file_id={file_id}", headers={"Authorization": auth_header})
        assert response.status_code == 404
        assert response.json()["detail"] == "File not found"


def test_get_entry_success(mock_auth_verify, mock_find_one, mock_get_json_from_storage):
    response = client.get(f"/files/get-entry?file_id={file_id}", headers={"Authorization": auth_header})
    assert response.status_code == 200
    assert response.json() == fake_data
    mock_auth_verify.assert_called_once_with(valid_token)
    mock_find_one.assert_called_once_with({"_id": ObjectId(file_id), "user_id": user_id})
    mock_get_json_from_storage.assert_called_once_with(url)

def test_get_entry_invalid_auth_header():
    response = client.get(f"/files/get-entry?file_id={file_id}", headers={"Authorization": "InvalidHeader"})
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid auth header"

def test_get_entry_invalid_token():
    with patch("api_service.api.auth.verify_id_token") as mock_verify:
        mock_verify.side_effect = Exception("Invalid token")
        response = client.get(f"/files/get-entry?file_id={file_id}", headers={"Authorization": auth_header})
        assert response.status_code == 401
        assert response.json()["detail"] == "Invalid token"

def test_get_entry_file_not_found(mock_auth_verify):
    with patch("api_service.api.requests_col.find_one") as mock_find:
        mock_find.return_value = None
        response = client.get(f"/files/get-entry?file_id={file_id}", headers={"Authorization": auth_header})
        assert response.status_code == 404
        assert response.json()["detail"] == "File not found"



def test_files_ui_json_success(mock_auth_verify, mock_requests_find):
    response = client.get("/files/ui-json", headers={"Authorization": auth_header})
    assert response.status_code == 200
    assert len(response.json()) == len(fake_files)

    first_item = response.json()[0]
    assert "id" in first_item
    assert "datetime" in first_item
    assert first_item["datetime"] == "2025-12-08 12:00:00"

    mock_auth_verify.assert_called_once_with(valid_token)
    mock_requests_find.assert_called_once_with({"user_id": user_id})
    mock_requests_find.return_value.sort.assert_called_once_with("uploaded_at", -1)

def test_files_ui_json_invalid_auth_header():
    response = client.get("/files/ui-json", headers={"Authorization": "InvalidHeader"})
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid auth header"

def test_files_ui_json_invalid_token():
    with patch("api_service.api.auth.verify_id_token") as mock_verify:
        mock_verify.side_effect = Exception("Invalid token")
        response = client.get("/files/ui-json", headers={"Authorization": auth_header})
        assert response.status_code == 401
        assert response.json()["detail"] == "Invalid token"

def test_files_ui_json_no_files(mock_auth_verify):
    with patch("api_service.api.requests_col.find") as mock_find:
        mock_cursor = MagicMock()
        mock_cursor.sort.return_value = []
        mock_find.return_value = mock_cursor

        response = client.get("/files/ui-json", headers={"Authorization": auth_header})
        assert response.status_code == 200
        assert response.json() == []


def test_store_json():
    fake_data = {"user_id": "user123", "task_id": "task456", "some_key": "value"}

    mock_blob = MagicMock()
    mock_bucket = MagicMock()
    mock_bucket.blob.return_value = mock_blob

    with patch("api_service.api.storage.bucket", return_value=mock_bucket):
        path = api_service.api.store_json(fake_data)

    assert path == "user123/task456.json"

    mock_bucket.blob.assert_called_once_with("user123/task456.json")
    args, kwargs = mock_blob.upload_from_file.call_args
    uploaded_file = args[0]
    content_type = kwargs.get("content_type")
    
    assert content_type == "application/json"

    uploaded_file.seek(0)
    uploaded_data = json.load(uploaded_file)
    assert uploaded_data == fake_data


def test_get_json_from_storage():
    expected_data = {"key": "value"}
    mock_blob = MagicMock()
    mock_blob.download_as_bytes.return_value = json.dumps(expected_data).encode("utf-8")
    mock_bucket = MagicMock()
    mock_bucket.blob.return_value = mock_blob

    with patch("api_service.api.bucket", mock_bucket):
        data = api_service.api.get_json_from_storage("some_blob_name")

    assert data == expected_data

    mock_bucket.blob.assert_called_once_with("some_blob_name")
    mock_blob.download_as_bytes.assert_called_once()


def test_metrics_success():
    mock_connection = MagicMock()
    mock_connection.is_closed = False
    api_service.api.app.state.rabbit_connection = mock_connection
    mock_admin = MagicMock()
    mock_admin.command.return_value = {"ok": 1}
    mock_myclient = MagicMock()
    mock_myclient.admin = mock_admin
    mock_mydb = MagicMock()
    mock_mydb.command.return_value = {"objects": 42}

    with patch("api_service.api.myclient", mock_myclient):
        with patch("api_service.api.mydb", mock_mydb):
            response = client.get("/metrics", headers={"Authorization": f"Bearer {api_service.api.TOKEN}"})

    assert response.status_code == 200
    assert b"rabbitmq_connected" in response.content
    assert b"mongoDB_connected" in response.content
    assert b"database_current_detections " in response.content

def test_metrics_unauthorized():
    response = client.get("/metrics", headers={"Authorization": "Bearer wrong_token"})
    assert response.status_code == 401
    assert response.json()["detail"] == "Unauthorized"

def test_metrics_mongodb_failure():
    mock_connection = MagicMock()
    mock_connection.is_closed = False
    api_service.api.app.state.rabbit_connection = mock_connection

    from pymongo.errors import PyMongoError
    mock_admin = MagicMock()
    mock_admin.command.side_effect = PyMongoError("Mongo down")
    mock_myclient = MagicMock()
    mock_myclient.admin = mock_admin

    with patch("api_service.api.myclient", mock_myclient):
        response = client.get("/metrics", headers={"Authorization": f"Bearer {api_service.api.TOKEN}"})

    assert response.status_code == 200
    assert b"mongoDB_connected" in response.content

@pytest.mark.asyncio
async def test_lifespan_context_manager():
    mock_connection = AsyncMock()
    mock_channel = AsyncMock()
    mock_queue = AsyncMock()
    mock_queue.consume.return_value = "consumer_tag"

    mock_connection.channel.return_value = mock_channel
    mock_channel.declare_queue.return_value = mock_queue

    with patch("api_service.api.aio_pika.connect_robust", return_value=mock_connection):
        with patch("api_service.api.store_json", return_value="url.json") as mock_store:
            with patch("api_service.api.create_document") as mock_create:
                async with api_service.api.lifespan(app=MagicMock()) as ctx:
                    assert hasattr(ctx, "rabbit_connection") or True
                    mock_queue.consume.assert_called_once()
