import pytest
import requests


@pytest.mark.api
@pytest.mark.high
class TestHomePage:
    """首页接口测试"""

    def test_dashboard_page_status_code(self):
        """测试用例1：首页能正常打开，返回状态码200"""
        # 发送请求访问首页
        response = requests.get("http://127.0.0.1:8000/")

        # 断言：状态码应该是200
        assert response.status_code == 200, \
            f"首页打不开！状态码是 {response.status_code}"

    def test_dashboard_page_contains_title(self):
        """测试用例2：页面里包含'房地产'三个字"""
        response = requests.get("http://127.0.0.1:8000/")

        # 断言：页面内容里应该有'房地产'
        assert "房地产" in response.text, \
            "页面里没找到'房地产'三个字，检查一下页面标题"
