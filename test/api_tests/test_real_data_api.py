import pytest
import requests


@pytest.mark.api
@pytest.mark.high
class TestRealDataAPI:
    """实时数据接口测试"""

    def test_status_code_200(self):
        """测试用例1：接口返回200"""
        # 👇 这里的路径改成你实际的接口路径
        response = requests.get("http://127.0.0.1:8000/api/get_real_data/")

        assert response.status_code == 200, \
            f"接口状态码错误：{response.status_code}"

    def test_returns_json(self):
        """测试用例2：返回格式是JSON"""
        response = requests.get("http://127.0.0.1:8000/api/get_real_data/")

        content_type = response.headers.get('Content-Type', '')
        assert 'application/json' in content_type, \
            f"返回格式不对，应该是JSON，实际是：{content_type}"

    def test_has_status_field(self):
        """测试用例3：返回数据里有status字段"""
        response = requests.get("http://127.0.0.1:8000/api/get_real_data/")
        data = response.json()

        assert 'status' in data, "返回数据里没有status字段"
        assert data['status'] == 'success', f"status应该是success，实际是：{data['status']}"

    def test_has_message_field(self):
        """测试用例4：返回数据里有message字段"""
        response = requests.get("http://127.0.0.1:8000/api/get_real_data/")
        data = response.json()

        assert 'message' in data, "返回数据里没有message字段"
        assert len(data['message']) > 0, "message不应该是空的"
