"""种子数据:创建一个演示租户 + 管理员 + 读者,供前端联调。

用法: .venv/bin/python scripts/seed_demo.py --confirm-development
幂等:已存在同名租户/用户时跳过。
"""
from __future__ import annotations

import argparse
import asyncio


async def main() -> None:
    from kbmesh.core.config import get_settings

    if get_settings().env != "dev":
        raise SystemExit("演示账号禁止写入生产环境(KBMESH_ENV=prod)")
    from sqlalchemy import text

    from kbmesh.db.base import get_session_factory
    from kbmesh.db.models import AppUser, Tenant
    from kbmesh.security.passwords import hash_password

    async with get_session_factory()() as session, session.begin():
        existing = await session.scalar(
            text("SELECT id FROM platform.kb_tenant WHERE name = :n"), {"n": "demo"}
        )
        if existing:
            tenant_id = existing
            print(f"租户 demo 已存在: {tenant_id}")
        else:
            tenant = Tenant(name="demo")
            session.add(tenant)
            await session.flush()
            tenant_id = tenant.id
            print(f"创建租户: {tenant_id}")

        for username, role, pwd in [
            ("admin", "platform_admin", "admin123"),
            ("manager", "tenant_admin", "manager123"),
            ("reader", "reader", "reader123"),
        ]:
            exists = await session.scalar(
                text("SELECT id FROM platform.kb_user WHERE tenant_id = :t AND username = :u"),
                {"t": tenant_id, "u": username},
            )
            if exists:
                print(f"  用户 {username} 已存在,跳过")
                continue
            session.add(AppUser(
                tenant_id=tenant_id, username=username, role=role,
                password_hash=hash_password(pwd),
            ))
            print(f"  创建用户: {username} / {role}")

    print(f"\n登录租户ID={tenant_id};账号 admin/manager/reader,演示口令见本脚本源码,勿用于生产。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirm-development",
        action="store_true",
        help="确认仅连接独立、可丢弃的开发数据库；禁止向共享或生产数据库写入演示账号",
    )
    args = parser.parse_args()
    if not args.confirm_development:
        parser.error("需要 --confirm-development；演示账号仅用于独立开发数据库")
    asyncio.run(main())