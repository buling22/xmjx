# xmjx/urls.py
from django.contrib import admin
from django.urls import path
from dashboard.views import dashboard, get_real_data  # 导入dashboard视图函数

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', dashboard, name='dashboard'),  # 首页显示dashboard
    path('api/get_real_data/', get_real_data, name='get_real_data'),
]