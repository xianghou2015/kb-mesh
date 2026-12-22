"""Credential-free tests of the actual user-role delegation policy."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kbmesh.core.tenancy import (  # noqa: E402
    ALL_ROLES,
    ROLE_INDEXER,
    ROLE_PLATFORM_ADMIN,
    ROLE_READER,
    ROLE_TENANT_ADMIN,
    TenantContext,
)


class RolePolicyTest(unittest.TestCase):
    def test_platform_administrator_can_manage_all_known_user_roles(self) -> None:
        ctx = TenantContext("a", "p", (ROLE_PLATFORM_ADMIN,))
        self.assertTrue(ctx.can_manage_users())
        self.assertTrue(all(ctx.can_manage_user_role(role) for role in ALL_ROLES))
        self.assertFalse(ctx.can_manage_user_role(ROLE_INDEXER))

    def test_tenant_administrator_cannot_manage_platform_role(self) -> None:
        ctx = TenantContext("a", "t", (ROLE_TENANT_ADMIN,))
        self.assertTrue(ctx.can_manage_users())
        self.assertTrue(ctx.can_manage_user_role(ROLE_READER))
        self.assertTrue(ctx.can_manage_user_role(ROLE_TENANT_ADMIN))
        self.assertFalse(ctx.can_manage_user_role(ROLE_PLATFORM_ADMIN))

    def test_reader_and_indexer_cannot_manage_users(self) -> None:
        for role in (ROLE_READER, ROLE_INDEXER, "unknown"):
            ctx = TenantContext("a", "u", (role,))
            self.assertFalse(ctx.can_manage_users())
            self.assertFalse(any(ctx.can_manage_user_role(target) for target in ALL_ROLES))


    def test_current_principal_must_match_single_current_role_and_active_tenant(self) -> None:
        ctx = TenantContext("a", "u", (ROLE_TENANT_ADMIN,))
        self.assertTrue(ctx.matches_current_principal(ROLE_TENANT_ADMIN, "active"))
        self.assertFalse(ctx.matches_current_principal(ROLE_READER, "active"))
        self.assertFalse(ctx.matches_current_principal(ROLE_TENANT_ADMIN, "disabled"))
        self.assertFalse(ctx.matches_current_principal(ROLE_INDEXER, "active"))
        multi = TenantContext("a", "u", (ROLE_READER, ROLE_PLATFORM_ADMIN))
        self.assertFalse(multi.matches_current_principal(ROLE_READER, "active"))
