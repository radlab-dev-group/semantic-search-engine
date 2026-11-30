# Generated manually for collection sharing

from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("system", "0001_initial"),
        ("data", "0003_indexing_jobs"),
    ]

    operations = [
        migrations.AddField(
            model_name="collectionofdocuments",
            name="shared_permission",
            field=models.TextField(default=None, null=True),
        ),
        migrations.AddField(
            model_name="collectionofdocuments",
            name="shared_with_organisation",
            field=models.BooleanField(default=False),
        ),
        migrations.AddField(
            model_name="collectionofdocuments",
            name="visible_to_users",
            field=models.ManyToManyField(
                blank=True,
                related_name="shared_collections",
                to="system.organisationuser",
            ),
        ),
    ]
